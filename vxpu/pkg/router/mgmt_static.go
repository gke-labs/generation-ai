// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package router

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	stderrors "errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	staticIndexFile         = "index.html"
	staticStatusJSONFile    = "status.json"
	staticSnapshotJSONFile  = "snapshot.json"
	staticInstancesDir      = "instances"
	staticPlanHTMLFile      = "plan.html"
	staticPlanJSONFile      = "plan.json"
	staticEstimatesHTMLFile = "estimates.html"
	staticEstimatesJSONFile = "estimates.json"
	maxSafeSegmentLen       = 64
)

// StaticSiteSnapshot holds the complete in-memory protobuf payloads needed to
// render a read-only static management UI directory.
type StaticSiteSnapshot struct {
	// Status is the fleet overview snapshot rendered to index.html and status.json.
	Status *pb.RouterStatus
	// Metadata records provenance and optional benchmark summaries written to snapshot.json.
	Metadata *pb.StaticSnapshotMetadata
	// Plans maps each instance key to its EXPLAIN ModelTree payload.
	Plans map[string]*planpb.ModelTree
	// Estimates maps each instance key to its catalog hardware estimates payload.
	Estimates map[string]*pb.InstanceEstimates
}

type instanceLoader struct {
	// loadPlan fetches the ModelTree for key and reports false when unavailable.
	loadPlan func(key string) (*planpb.ModelTree, bool, error)
	// loadEstimates fetches InstanceEstimates for key and reports false when unavailable.
	loadEstimates func(key string) (*pb.InstanceEstimates, bool, error)
}

// ExportStaticSite exports the router's current in-memory management UI as a
// self-contained read-only static directory with subpath-safe relative links
// and protojson snapshots.
func (s *Server) ExportStaticSite(dir string, meta *pb.StaticSnapshotMetadata) error {
	return exportStaticSite(dir, s.RouterStatus(), meta, instanceLoader{
		loadPlan: func(key string) (*planpb.ModelTree, bool, error) {
			tree, err := s.InstanceModelTree(key)
			if stderrors.Is(err, errInstanceNotFound) || stderrors.Is(err, errPlanUnavailable) {
				return nil, false, nil
			}
			return tree, err == nil, err
		},
		loadEstimates: func(key string) (*pb.InstanceEstimates, bool, error) {
			est, _, err := s.instanceEstimates(key)
			if stderrors.Is(err, errInstanceNotFound) || stderrors.Is(err, errEstimatesUnavailable) {
				return nil, false, nil
			}
			return est, err == nil, err
		},
	})
}

// ExportStaticSiteFromURL fetches protojson management snapshots from a live
// vxpu-router management HTTP server at mgmtURL and writes the read-only static
// management UI into dir using the shared router and kernelplan templates.
func ExportStaticSiteFromURL(ctx context.Context, client *http.Client, mgmtURL, dir string, meta *pb.StaticSnapshotMetadata) error {
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	baseURL := strings.TrimRight(mgmtURL, "/")
	if baseURL == "" {
		return stderrors.New("management URL must not be empty")
	}
	st := &pb.RouterStatus{}
	found, err := fetchProtoJSON(ctx, client, baseURL+"/", st)
	if err != nil {
		return fmt.Errorf("fetching router status from %s: %w", baseURL, err)
	}
	if !found {
		return fmt.Errorf("router management index %s returned 404 Not Found", baseURL)
	}
	return exportStaticSite(dir, st, meta, instanceLoader{
		loadPlan: func(key string) (*planpb.ModelTree, bool, error) {
			tree := &planpb.ModelTree{}
			ok, err := fetchProtoJSON(ctx, client, baseURL+"/instances/"+url.PathEscape(key)+"/plan", tree)
			return tree, ok, err
		},
		loadEstimates: func(key string) (*pb.InstanceEstimates, bool, error) {
			est := &pb.InstanceEstimates{}
			ok, err := fetchProtoJSON(ctx, client, baseURL+"/instances/"+url.PathEscape(key)+"/estimates", est)
			return est, ok, err
		},
	})
}

func exportStaticSite(dir string, st *pb.RouterStatus, meta *pb.StaticSnapshotMetadata, loader instanceLoader) error {
	statusCopy := proto.Clone(st).(*pb.RouterStatus)
	snap := &StaticSiteSnapshot{
		Status:    statusCopy,
		Metadata:  normalizeSnapshotMetadata(meta),
		Plans:     make(map[string]*planpb.ModelTree),
		Estimates: make(map[string]*pb.InstanceEstimates),
	}
	for _, inst := range statusCopy.GetInstances() {
		key := inst.GetKey()
		if inst.GetHasPlan() {
			tree, ok, err := loader.loadPlan(key)
			if err != nil {
				return fmt.Errorf("loading plan tree for instance %q: %w", key, err)
			}
			inst.HasPlan = ok
			if ok {
				snap.Plans[key] = tree
			}
		}
		if inst.GetHasEstimates() {
			est, ok, err := loader.loadEstimates(key)
			if err != nil {
				return fmt.Errorf("loading hardware estimates for instance %q: %w", key, err)
			}
			inst.HasEstimates = ok
			if ok {
				snap.Estimates[key] = est
			}
		}
	}
	return WriteStaticSite(dir, snap)
}

// WriteStaticSite writes a complete read-only static management UI directory
// from snap using the same Go HTML templates and protojson serializers as the
// live router management handler. Any stale subdirectories under instances/ are
// cleared before writing.
func WriteStaticSite(dir string, snap *StaticSiteSnapshot) error {
	if snap == nil {
		return stderrors.New("static site snapshot must not be nil")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("creating static site directory %s: %w", dir, err)
	}
	if err := os.RemoveAll(filepath.Join(dir, staticInstancesDir)); err != nil {
		return fmt.Errorf("clearing stale instances directory: %w", err)
	}

	statusCopy := &pb.RouterStatus{}
	if snap.Status != nil {
		statusCopy = proto.Clone(snap.Status).(*pb.RouterStatus)
	}
	meta := normalizeSnapshotMetadata(snap.Metadata)

	usedDirs := make(map[string]string, len(statusCopy.GetInstances()))
	indexRows := make([]mgmtIndexInstance, 0, len(statusCopy.GetInstances()))
	for _, inst := range statusCopy.GetInstances() {
		row, err := writeStaticInstance(dir, inst, snap, meta, usedDirs)
		if err != nil {
			return err
		}
		indexRows = append(indexRows, row)
	}

	if err := writeProtoJSONFile(filepath.Join(dir, staticStatusJSONFile), statusCopy); err != nil {
		return err
	}
	if err := writeProtoJSONFile(filepath.Join(dir, staticSnapshotJSONFile), meta); err != nil {
		return err
	}
	indexHTML, err := renderMgmtIndexHTML(mgmtIndexView{
		Status:           statusCopy,
		Instances:        indexRows,
		Static:           meta,
		Benchmarks:       meta.GetBenchmarks(),
		StatusJSONHref:   staticStatusJSONFile,
		SnapshotJSONHref: staticSnapshotJSONFile,
	})
	if err != nil {
		return fmt.Errorf("rendering static index HTML: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, staticIndexFile), indexHTML, 0o644); err != nil {
		return fmt.Errorf("writing %s: %w", staticIndexFile, err)
	}
	return nil
}

func writeStaticInstance(dir string, inst *pb.FleetInstance, snap *StaticSiteSnapshot, meta *pb.StaticSnapshotMetadata, usedDirs map[string]string) (mgmtIndexInstance, error) {
	key := inst.GetKey()
	instDirName := StaticInstanceDir(key)
	if prevKey, exists := usedDirs[instDirName]; exists && prevKey != key {
		return mgmtIndexInstance{}, fmt.Errorf("instance directory collision %q for keys %q and %q", instDirName, prevKey, key)
	}
	usedDirs[instDirName] = key

	tree, est := snap.Plans[key], snap.Estimates[key]
	inst.HasPlan, inst.HasEstimates = tree != nil, est != nil
	row := mgmtIndexInstance{Instance: inst}
	if tree == nil && est == nil {
		return row, nil
	}

	instDir := filepath.Join(dir, staticInstancesDir, instDirName)
	if err := os.MkdirAll(instDir, 0o755); err != nil {
		return mgmtIndexInstance{}, fmt.Errorf("creating instance directory %s: %w", instDir, err)
	}
	relPrefix := staticInstancesDir + "/" + instDirName + "/"
	if tree != nil {
		row.PlanHref = relPrefix + staticPlanHTMLFile
		row.PlanJSONHref = relPrefix + staticPlanJSONFile
		opts := kernelplan.TreeHTMLOptions{FleetHref: "../../" + staticIndexFile, JSONHref: staticPlanJSONFile, Static: meta}
		if est != nil {
			opts.EstimatesHref = staticEstimatesHTMLFile
		}
		htmlBytes, err := kernelplan.RenderTreeHTMLWithOptions(tree, opts)
		if err != nil {
			return mgmtIndexInstance{}, fmt.Errorf("rendering static plan for instance %q: %w", key, err)
		}
		if err := writeStaticPage(instDir, staticPlanJSONFile, staticPlanHTMLFile, tree, htmlBytes); err != nil {
			return mgmtIndexInstance{}, fmt.Errorf("writing static plan for instance %q: %w", key, err)
		}
	}
	if est != nil {
		row.EstimatesHref = relPrefix + staticEstimatesHTMLFile
		row.EstimatesJSONHref = relPrefix + staticEstimatesJSONFile
		opts := estimatesRenderOptions{FleetHref: "../../" + staticIndexFile, EstimatesJSONHref: staticEstimatesJSONFile, Static: meta}
		if tree != nil {
			opts.PlanHref = staticPlanHTMLFile
		}
		htmlBytes, err := renderEstimatesHTML(est, tree != nil, opts)
		if err != nil {
			return mgmtIndexInstance{}, fmt.Errorf("rendering static estimates for instance %q: %w", key, err)
		}
		if err := writeStaticPage(instDir, staticEstimatesJSONFile, staticEstimatesHTMLFile, est, htmlBytes); err != nil {
			return mgmtIndexInstance{}, fmt.Errorf("writing static estimates for instance %q: %w", key, err)
		}
	}
	return row, nil
}

// StaticInstanceDir returns a deterministic, path-traversal-safe, GitHub
// Pages-safe directory name for an instance key under instances/. Keys of at
// most 64 characters containing only ASCII letters, digits, '.', '_', and '-'
// without a leading '.' or '_' or ".." are returned unchanged.
func StaticInstanceDir(key string) string {
	if isSafePathSegment(key) {
		return key
	}
	var b strings.Builder
	for i := range len(key) {
		c := key[i]
		if isASCIIAlnum(c) || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	sum := sha256.Sum256([]byte(key))
	prefix := strings.Trim(b.String(), "_-")
	if prefix == "" {
		prefix = "instance"
	}
	if len(prefix) > 32 {
		prefix = prefix[:32]
	}
	return prefix + "-" + hex.EncodeToString(sum[:4])
}

func isSafePathSegment(s string) bool {
	if s == "" || len(s) > maxSafeSegmentLen || s[0] == '.' || s[0] == '_' || strings.Contains(s, "..") {
		return false
	}
	for i := range len(s) {
		c := s[i]
		if !isASCIIAlnum(c) && c != '.' && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

func isASCIIAlnum(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

func normalizeSnapshotMetadata(meta *pb.StaticSnapshotMetadata) *pb.StaticSnapshotMetadata {
	out := &pb.StaticSnapshotMetadata{}
	if meta != nil {
		out = proto.Clone(meta).(*pb.StaticSnapshotMetadata)
	}
	if out.CapturedAtRfc3339 == "" {
		out.CapturedAtRfc3339 = time.Now().UTC().Format(time.RFC3339)
	}
	return out
}

func writeStaticPage(instDir, jsonFile, htmlFile string, msg proto.Message, htmlBytes []byte) error {
	if err := writeProtoJSONFile(filepath.Join(instDir, jsonFile), msg); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(instDir, htmlFile), htmlBytes, 0o644); err != nil {
		return fmt.Errorf("writing %s: %w", htmlFile, err)
	}
	return nil
}

func writeProtoJSONFile(path string, msg proto.Message) error {
	data, err := marshalProtoJSON(msg)
	if err != nil {
		return fmt.Errorf("marshaling %s: %w", filepath.Base(path), err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("writing %s: %w", path, err)
	}
	return nil
}

func fetchProtoJSON(ctx context.Context, client *http.Client, targetURL string, dst proto.Message) (bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return false, err
	}
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return false, err
	}
	body, readErr := io.ReadAll(resp.Body)
	closeErr := resp.Body.Close()
	if err := stderrors.Join(readErr, closeErr); err != nil {
		return false, err
	}
	if resp.StatusCode == http.StatusNotFound {
		return false, nil
	}
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("GET %s returned HTTP %s: %s", targetURL, resp.Status, strings.TrimSpace(string(body)))
	}
	if err := protojson.Unmarshal(body, dst); err != nil {
		return false, fmt.Errorf("unmarshaling %s: %w", targetURL, err)
	}
	return true, nil
}
