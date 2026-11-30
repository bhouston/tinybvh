#!/bin/sh
# Builds bvh.js, the scene and reference tracer of the WebGPU example, with Emscripten. Run it
# from this folder, with em++ on the path (emsdk), then serve the repository root, for example
# with "python3 -m http.server", and open examples/webgpu/.
set -e
em++ -std=c++20 -O3 -I../.. bvh.cpp -o bvh.js \
	-sMODULARIZE=1 -sEXPORT_ES6=1 -sSINGLE_FILE=1 -sALLOW_MEMORY_GROWTH=1 \
	-sEXPORTED_FUNCTIONS=_scene_alloc,_scene_build,_scene_data,_scene_size,_scene_trace,_malloc \
	-sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPU32
echo "built bvh.js"
