// Scene and reference tracer of the WebGPU example, compiled to WebAssembly: see build.sh.
// Builds a grid of instances of one mesh, hands the BVH buffers to JavaScript for the GPU and
// traces rays on the CPU for comparison.

#define NO_THREADED_BUILDS // plain WebAssembly has no threads
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <emscripten.h>
#include <vector>

using namespace tinybvh;

static bvhvec4* verts = 0;
static BVH8_CWBVH blas;				// what traverse_cwbvh.wgsl reads
static BVH_GPU blas2, tlas;			// what traverse_bvh2.wgsl and traverse_tlas.wgsl read
static BVH refBlas, refTlas;		// the same scene for the CPU, which cannot trace a tlas over a BVH8_CWBVH
static std::vector<BLASInstance> instances;
static uint32_t blasDesc[2] = { 0, 0 };	// first block of the one blas in the node and triangle buffers
static float bounds[6];

extern "C" {

// room for the vertices of the mesh: three per triangle, 16 bytes each.
EMSCRIPTEN_KEEPALIVE float* scene_alloc( uint32_t triCount )
{
	verts = (bvhvec4*)malloc64( (size_t)triCount * 48 );
	return (float*)verts;
}

EMSCRIPTEN_KEEPALIVE void scene_build( uint32_t triCount, uint32_t grid )
{
	blas.BuildHQ( verts, triCount );
	blas2.Build( verts, triCount );
	// a grid of instances, with the bounds of the mesh as the spacing
	const bvhvec3 size = blas.aabbMax - blas.aabbMin;
	instances.resize( grid * grid * grid );
	for (uint32_t i = 0, x = 0; x < grid; x++) for (uint32_t y = 0; y < grid; y++) for (uint32_t z = 0; z < grid; z++, i++)
	{
		instances[i] = BLASInstance( 0 );
		instances[i].transform[3] = x * size.x * 1.2f;
		instances[i].transform[7] = y * size.y * 1.2f;
		instances[i].transform[11] = z * size.z * 1.2f;
	}
	BVHBase* blasList[] = { &blas };
	tlas.Build( instances.data(), (uint32_t)instances.size(), blasList, 1 );
	refBlas.Build( verts, triCount );
	static BVHBase* refList[] = { &refBlas }; // the tlas keeps this list for its queries
	refTlas.Build( instances.data(), (uint32_t)instances.size(), refList, 1 );
	memcpy( bounds, &tlas.aabbMin, 12 ), memcpy( bounds + 3, &tlas.aabbMax, 12 );
}

// buffers for the GPU: 0 cwbvhNodes, 1 cwbvhTris, 2 bvhNodes, 3 bvhTris, 4 tlasNodes, 5 tlasIdx,
// 6 instances, 7 blasDesc, 8 verts, 9 scene bounds.
EMSCRIPTEN_KEEPALIVE const void* scene_data( uint32_t i )
{
	const void* data[] = { blas.bvh8Data, blas.bvh8Tris, blas2.bvhNode, blas2.orderedVerts.data,
		tlas.bvhNode, tlas.bvh.primIdx, instances.data(), blasDesc, verts, bounds };
	return data[i];
}

EMSCRIPTEN_KEEPALIVE uint32_t scene_size( uint32_t i )
{
	const size_t size[] = { (size_t)blas.usedBlocks * 16, (size_t)blas.usedTriBlocks * 16, (size_t)blas2.usedNodes * 64,
		(size_t)blas2.idxCount * 48, (size_t)tlas.usedNodes * 64, (size_t)tlas.bvh.idxCount * 4,
		instances.size() * sizeof( BLASInstance ), 8, (size_t)blas.triCount * 48, 24 };
	return (uint32_t)size[i];
}

// Reference for the check of the kernels. A ray is origin, tmax, direction and padding; a result
// is the eight words the "check" shader writes.
EMSCRIPTEN_KEEPALIVE void scene_trace( const float* rays, uint32_t* results, uint32_t count )
{
	for (uint32_t i = 0; i < count; i++, rays += 8, results += 8)
	{
		const bvhvec3 O( rays[0], rays[1], rays[2] ), D( rays[4], rays[5], rays[6] );
		Ray ray( O, D, rays[3] ), ray2( O, D, rays[3] );
		refTlas.Intersect( ray );
		blas2.Intersect( ray2 );
		memcpy( results, &ray.hit.t, 12 );
		results[3] = ray.hit.prim, results[4] = ray.hit.inst;
		results[5] = refTlas.IsOccluded( Ray( O, D, rays[3] ) );
		memcpy( results + 6, &ray2.hit.t, 4 );
		results[7] = ray2.hit.prim;
	}
}

}
