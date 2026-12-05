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

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/fileutil"
)

// compilerInputPaths lists repository paths that affect AOTInductor package compilation.
// Keep this list aligned with the compiled package cache key in .github/workflows/gpu-periodics.yaml.
var compilerInputPaths = []string{
	"vxpu/images/executor/Dockerfile",
	"vxpu/pkg/kernelplan",
	"vxpu/python",
}

type ociManifestRef struct {
	// Config is the OCI config descriptor referenced by the manifest.
	Config *ociDescriptorRef `json:"config"`
	// Layers lists the content blob descriptors referenced by the manifest.
	Layers []ociDescriptorRef `json:"layers"`
}

type ociDescriptorRef struct {
	// Digest is the sha256:<hex> content digest of the referenced blob.
	Digest string `json:"digest"`
}

// compilerSoftwareVersion hashes the repository files that affect AOTInductor
// compilation into a deterministic software version for vxpu-agent and plan keys.
func compilerSoftwareVersion(repoRoot string) (string, error) {
	h := sha256.New()
	fileCount := 0
	for _, relInput := range compilerInputPaths {
		fullInput := filepath.Join(repoRoot, filepath.FromSlash(relInput))
		info, err := os.Stat(fullInput)
		if err != nil {
			return "", fmt.Errorf("stat compiler input %s: %w", relInput, err)
		}
		if !info.IsDir() {
			if err := hashCompilerFile(h, relInput, fullInput, info.Size()); err != nil {
				return "", err
			}
			fileCount++
			continue
		}
		err = filepath.WalkDir(fullInput, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			name := d.Name()
			if d.IsDir() {
				if path != fullInput && skipCompilerDir(name) {
					return filepath.SkipDir
				}
				return nil
			}
			if !d.Type().IsRegular() || skipCompilerFile(name) {
				return nil
			}
			rel, err := filepath.Rel(repoRoot, path)
			if err != nil {
				return err
			}
			fi, err := d.Info()
			if err != nil {
				return err
			}
			if err := hashCompilerFile(h, filepath.ToSlash(rel), path, fi.Size()); err != nil {
				return err
			}
			fileCount++
			return nil
		})
		if err != nil {
			return "", fmt.Errorf("walking compiler input %s: %w", relInput, err)
		}
	}
	if fileCount == 0 {
		return "", errors.New("no compiler input files found")
	}
	return "compiler-" + hex.EncodeToString(h.Sum(nil)[:16]), nil
}

func skipCompilerDir(name string) bool {
	switch name {
	case "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist", ".git":
		return true
	}
	return strings.HasSuffix(name, ".egg-info")
}

func skipCompilerFile(name string) bool {
	return name == ".DS_Store" || strings.HasSuffix(name, ".pyc") || strings.HasSuffix(name, ".pyo")
}

func hashCompilerFile(w io.Writer, relPath, fullPath string, size int64) error {
	f, err := os.Open(fullPath)
	if err != nil {
		return fmt.Errorf("opening compiler input %s: %w", relPath, err)
	}
	err = hashCompilerReader(w, relPath, size, f)
	if cerr := f.Close(); cerr != nil {
		return errors.Join(err, fmt.Errorf("closing compiler input %s: %w", relPath, cerr))
	}
	return err
}

func hashCompilerReader(w io.Writer, relPath string, size int64, r io.Reader) error {
	if _, err := fmt.Fprintf(w, "%s\x00%s\x00", relPath, strconv.FormatInt(size, 10)); err != nil {
		return err
	}
	if _, err := io.Copy(w, r); err != nil {
		return fmt.Errorf("reading compiler input %s: %w", relPath, err)
	}
	_, err := w.Write([]byte{0})
	return err
}

// syncPackageStore copies compiled package and body-outcome OCI artifacts from
// srcDir to dstDir using modelstore's local blobstore layout. Unreferenced blobs
// (such as multi-GB Hugging Face weight shards) and unrelated repositories are skipped.
func syncPackageStore(ctx context.Context, srcDir, dstDir string) (int, error) {
	if srcDir == "" || dstDir == "" {
		return 0, nil
	}
	srcRefsDir := filepath.Join(srcDir, "refs")
	entries, err := os.ReadDir(srcRefsDir)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, fmt.Errorf("reading package store refs %s: %w", srcRefsDir, err)
	}
	for _, dir := range []string{filepath.Join(dstDir, "blobs"), filepath.Join(dstDir, "refs", ".tmp")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return 0, fmt.Errorf("creating package store directory %s: %w", dir, err)
		}
	}

	synced := 0
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		key := decodeRefKey(entry.Name())
		if !isCachedPackageTagKey(key) {
			continue
		}
		repo, ok := repoFromTagKey(key)
		if !ok {
			continue
		}
		ok, err := syncPackageTag(ctx, srcDir, dstDir, key, repo)
		if err != nil {
			return synced, err
		}
		if ok {
			synced++
		}
	}
	return synced, nil
}

func syncPackageTag(ctx context.Context, srcDir, dstDir, tagKey, repo string) (bool, error) {
	log := klog.FromContext(ctx)
	tagBytes, ok, err := readOptionalFile(filepath.Join(srcDir, "refs", encodeRefKey(tagKey)))
	if err != nil || !ok {
		return false, err
	}
	digest := strings.TrimSpace(string(tagBytes))
	manifestSHA, ok := parseSHA256Digest(digest)
	if !ok {
		log.Info("Skipping package tag with invalid digest", "tag", tagKey, "digest", digest)
		return false, nil
	}

	manifestRefKey := "manifests/" + repo + "/" + digest
	manifestRecBytes, ok, err := readOptionalFile(filepath.Join(srcDir, "refs", encodeRefKey(manifestRefKey)))
	if err != nil || !ok {
		return false, err
	}
	manifestBody, ok, err := readOptionalFile(filepath.Join(srcDir, "blobs", manifestSHA))
	if err != nil || !ok {
		return false, err
	}
	shas, ok := collectManifestBlobs(manifestBody, manifestSHA)
	if !ok {
		log.Info("Skipping package tag with invalid manifest", "tag", tagKey)
		return false, nil
	}
	for _, sha := range shas {
		copied, err := copyOrLinkBlob(ctx, filepath.Join(srcDir, "blobs", sha), filepath.Join(dstDir, "blobs", sha))
		if err != nil {
			return false, err
		}
		if !copied {
			log.Info("Skipping package tag with missing blob", "tag", tagKey, "sha", sha)
			return false, nil
		}
	}

	tmpDir := filepath.Join(dstDir, "refs", ".tmp")
	if err := writeAtomicInDir(tmpDir, filepath.Join(dstDir, "refs", encodeRefKey(manifestRefKey)), manifestRecBytes); err != nil {
		return false, fmt.Errorf("writing manifest ref %s: %w", manifestRefKey, err)
	}
	if err := writeAtomicInDir(tmpDir, filepath.Join(dstDir, "refs", encodeRefKey(tagKey)), tagBytes); err != nil {
		return false, fmt.Errorf("writing tag ref %s: %w", tagKey, err)
	}
	return true, nil
}

func collectManifestBlobs(manifestBody []byte, manifestSHA string) ([]string, bool) {
	var manifest ociManifestRef
	if err := json.Unmarshal(manifestBody, &manifest); err != nil {
		return nil, false
	}
	shas := []string{manifestSHA}
	if manifest.Config != nil && manifest.Config.Digest != "" {
		sha, ok := parseSHA256Digest(manifest.Config.Digest)
		if !ok {
			return nil, false
		}
		shas = append(shas, sha)
	}
	for _, layer := range manifest.Layers {
		sha, ok := parseSHA256Digest(layer.Digest)
		if !ok {
			return nil, false
		}
		shas = append(shas, sha)
	}
	return shas, true
}

func readOptionalFile(path string) ([]byte, bool, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, fmt.Errorf("reading %s: %w", path, err)
	}
	return data, true, nil
}

func isCachedPackageTagKey(key string) bool {
	return strings.HasPrefix(key, "tags/vxpu-packages/") || strings.HasPrefix(key, "tags/vxpu-body-outcomes/")
}

func repoFromTagKey(key string) (string, bool) {
	rest, ok := strings.CutPrefix(key, "tags/")
	if !ok {
		return "", false
	}
	i := strings.LastIndex(rest, "/")
	if i <= 0 || i == len(rest)-1 {
		return "", false
	}
	return rest[:i], true
}

func encodeRefKey(key string) string  { return strings.ReplaceAll(key, "/", "%2F") }
func decodeRefKey(name string) string { return strings.ReplaceAll(name, "%2F", "/") }

func parseSHA256Digest(digest string) (string, bool) {
	sha, ok := strings.CutPrefix(digest, "sha256:")
	if !ok || len(sha) != 64 {
		return "", false
	}
	for i := 0; i < len(sha); i++ {
		if c := sha[i]; (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return "", false
		}
	}
	return sha, true
}

func copyOrLinkBlob(ctx context.Context, srcPath, dstPath string) (bool, error) {
	srcInfo, err := os.Stat(srcPath)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("stat source blob %s: %w", srcPath, err)
	}
	dstInfo, err := os.Stat(dstPath)
	if err == nil && dstInfo.Size() == srcInfo.Size() {
		return true, nil
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return false, fmt.Errorf("stat destination blob %s: %w", dstPath, err)
	}
	err = os.Link(srcPath, dstPath)
	if err == nil {
		return true, nil
	}
	klog.FromContext(ctx).V(2).Info("Hardlinking blob failed; falling back to copy", "src", srcPath, "dst", dstPath, "error", err)

	src, err := os.Open(srcPath)
	if err != nil {
		return false, fmt.Errorf("opening source blob %s: %w", srcPath, err)
	}
	defer func() {
		if cerr := src.Close(); cerr != nil {
			klog.FromContext(ctx).Error(cerr, "closing source blob", "path", srcPath)
		}
	}()
	tmp, err := fileutil.CreateTemp(filepath.Dir(dstPath), "upload-*")
	if err != nil {
		return false, fmt.Errorf("creating temp blob for %s: %w", dstPath, err)
	}
	defer tmp.Cleanup()
	if _, err := io.Copy(tmp, src); err != nil {
		return false, fmt.Errorf("copying blob %s: %w", srcPath, err)
	}
	if err := tmp.Rename(dstPath); err != nil {
		return false, fmt.Errorf("publishing blob %s: %w", dstPath, err)
	}
	return true, nil
}

func writeAtomicInDir(tmpDir, dstPath string, data []byte) error {
	tmp, err := fileutil.CreateTemp(tmpDir, "ref-*")
	if err != nil {
		return err
	}
	defer tmp.Cleanup()
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	return tmp.Rename(dstPath)
}
