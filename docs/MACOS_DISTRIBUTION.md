# Apple Silicon CLI distribution

**Local packaging only.** Runtime, license, signing, notarization and clean installation evidence remain open. This is separate from publishing a release. The repository does not contain a top-level project license. Resolve project redistribution rights with the owner before transferring binaries.

## Prepare the package

Use macOS, Xcode Command Line Tools and Python 3. Select one [built executable](MACOS_WORKFLOWS.md) and a new archive name. Use a dedicated flat directory of reviewed UTF-8 license and notice files. Review the project, cJSON, stb_image, any bundled Khronos headers or shader material and optional components actually shipped. Weights, settings, drivers, private files and external speech libraries stay outside this package. Review terms and dependencies separately for any later additions.

```sh
scripts/package-macos.sh "$PWD/build/macos/vkllm-metal" "$PWD/build/macos/metal-arm64.zip" "$NOTICES"
```

The script checks for an arm64 slice and refuses existing outputs. It creates an archive with a stable directory name, modes and timestamps, plus a sibling checksum. The dependency list records the executable's linked libraries. Dynamic loads such as MoltenVK and Sherpa also require review. Check the target OS, deployment target, installed loader and architecture of each dependency. Record the exact source revision, any local changes, compiler, flags and selected backend with the artifact.

## Local inspection and rollback

In the archive directory, verify the checksum and unpack into a fresh location. A checksum from the same source can detect corruption but provides no independent publisher identity.

```sh
shasum -a 256 -c metal-arm64.zip.sha256
unpack=$(mktemp -d)
ditto -x -k metal-arm64.zip "$unpack"
cd "$unpack/vkllm-macos-arm64"
shasum -a 256 -c SHA256SUMS
cat dependencies.txt
./bin/vkllm --show-config
```

Keep the prior installation intact. Run the new binary by its absolute path before changing PATH. Roll back by selecting the previous path. Confirm configuration and library lookup from another directory. Verify first use, restart, interrupted generation and recovery on a clean Apple Silicon machine before distributing.

## Publisher steps require separate authorization

Sign a dedicated copy using the publisher's Developer ID Application identity and hardened runtime before packaging. Verify the signature on the extracted executable. Submit only the approved archive to [Apple’s notarization service](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow) using a keychain profile, check acceptance and verify Gatekeeper behavior on a clean machine. Keep credentials private. ZIP files cannot themselves carry a stapled ticket. Use a supported signed distribution container when offline ticket verification is required. The script never signs, submits or uploads.
