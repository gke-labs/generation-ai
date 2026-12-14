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
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
)

// overlayDirs lists the top-level directories inside the vxpu-agent overlay image.
var overlayDirs = []string{"bin", "python"}

// copyOverlay copies the vxpu-agent overlay directories (/bin and /python) from
// srcRoot into dstRoot, preserving regular file permissions. It overwrites
// existing files so Kubernetes initContainer retries remain idempotent.
func copyOverlay(srcRoot, dstRoot string) error {
	if dstRoot == "" {
		return fmt.Errorf("destination overlay directory cannot be empty")
	}
	for _, dir := range overlayDirs {
		srcDir := filepath.Join(srcRoot, dir)
		dstDir := filepath.Join(dstRoot, dir)
		if err := copyDirTree(srcDir, dstDir); err != nil {
			return fmt.Errorf("copying overlay %s: %w", dir, err)
		}
	}
	return nil
}

func copyDirTree(srcDir, dstDir string) error {
	return filepath.WalkDir(srcDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(srcDir, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dstDir, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return nil
		}
		return copyRegularFile(path, target, info.Mode().Perm())
	})
}

func copyRegularFile(srcPath, dstPath string, perm fs.FileMode) (err error) {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return err
	}
	src, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer func() {
		err = errors.Join(err, src.Close())
	}()

	dst, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	if _, err = io.Copy(dst, src); err != nil {
		return errors.Join(err, dst.Close())
	}
	if err = dst.Chmod(perm); err != nil {
		return errors.Join(err, dst.Close())
	}
	return dst.Close()
}
