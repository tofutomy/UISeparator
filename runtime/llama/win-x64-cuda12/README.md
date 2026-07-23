# Bundled llama.cpp runtime

This directory is populated by `scripts/fetch_llama_runtime.ps1` from the official llama.cpp
`b9637` Windows x64 CUDA 12.4 release. The portable application resolves `llama-server.exe`
only from this directory; users never configure an external executable.

Large binaries are intentionally excluded from source control. The build fails when the runtime
is missing or when its generated `files.json` hashes do not validate.

