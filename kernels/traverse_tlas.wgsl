// ============================================================================
//
//        T R A V E R S E _ T L A S   ( W G S L )
//
// ============================================================================

// WebGPU port of traverse_tlas.cl. Here, the TLAS is expected to be in 'BVH_GPU' format, and
// every BLAS in 'BVH8_CWBVH' format. Concatenate this file after traverse_bvh2.wgsl ( for the
// BVHNode struct ) and traverse_cwbvh.wgsl, with the shader that uses it, which declares
//
//   @group( .. ) @binding( .. ) var<storage, read> tlasNodes: array<BVHNode>;  // BVH_GPU::bvhNode of the tlas
//   @group( .. ) @binding( .. ) var<storage, read> tlasIdx: array<u32>;        // BVH_GPU::bvh.primIdx of the tlas
//   @group( .. ) @binding( .. ) var<storage, read> instances: array<Instance>; // the BLASInstance array
//   @group( .. ) @binding( .. ) var<storage, read> blasDesc: array<vec2u>;     // per blas: first block in cwbvhNodes, cwbvhTris
//
// The hit is returned as t, u, v, with the primitive and instance index in 'hitPrim' and
// 'hitInst'; t equals 'tmax' when nothing is hit.

const TLAS_STACK_SIZE = 32u;

// BLASInstance as tinybvh stores it. The matrices are row-major there and so arrive transposed:
// a point transforms as ( vec4f( p, 1 ) * m ).xyz.
struct Instance
{
	transform: mat4x4f,
	invTransform: mat4x4f,
	aabbMin: vec3f, blasIdx: u32,
	aabbMax: vec3f, mask: u32,
	dummy: array<u32, 8>, // padding to 64 bytes
}

fn traverse_tlas( O: vec3f, D: vec3f, rD: vec3f, tmax: f32, hitPrim: ptr<function, u32>, hitInst: ptr<function, u32> ) -> vec3f
{
	// initialize return data
	var hit = vec3f( tmax, 0, 0 );
	// traverse BVH
	var nodeIdx = 0u;
	var stack: array<u32, TLAS_STACK_SIZE>;
	var stackPtr = 0u;
	loop
	{
		if ((nodeIdx & 0x80000000u) != 0u)
		{
			// process leaf node
			let instCount = (nodeIdx >> 24u) & 127u;
			let firstInst = nodeIdx & 0xffffffu;
			for (var i = 0u; i < instCount; i++)
			{
				let instIdx = tlasIdx[firstInst + i];
				let inst = &instances[instIdx];
				let Oblas = (vec4f( O, 1 ) * inst.invTransform).xyz;
				let Dblas = (vec4f( D, 0 ) * inst.invTransform).xyz;
				let blas = blasDesc[inst.blasIdx];
				var blasPrim = 0u;
				let blasHit = traverse_cwbvh( blas.x, blas.y, Oblas, Dblas, 1 / Dblas, hit.x, &blasPrim );
				if (blasHit.x < hit.x)
				{
					hit = blasHit;
					*hitPrim = blasPrim;
					*hitInst = instIdx;
				}
			}
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
			continue;
		}
		// child AABB intersection tests
		let node = &tlasNodes[nodeIdx];
		let t1a = (node.lmin - O) * rD;
		let t2a = (node.lmax - O) * rD;
		let t1b = (node.rmin - O) * rD;
		let t2b = (node.rmax - O) * rD;
		let minta = min( t1a, t2a );
		let maxta = max( t1a, t2a );
		let mintb = min( t1b, t2b );
		let maxtb = max( t1b, t2b );
		let tmina = max( max( max( minta.x, minta.y ), minta.z ), 0 );
		let tminb = max( max( max( mintb.x, mintb.y ), mintb.z ), 0 );
		let tmaxa = min( min( min( maxta.x, maxta.y ), maxta.z ), hit.x );
		let tmaxb = min( min( min( maxtb.x, maxtb.y ), maxtb.z ), hit.x );
		let hitA = tmina <= tmaxa;
		let hitB = tminb <= tmaxb;
		// traverse nearest child first
		if (hitA && hitB)
		{
			let swap = tminb < tmina;
			stack[stackPtr] = select( node.right, node.left, swap );
			stackPtr++;
			nodeIdx = select( node.left, node.right, swap );
		}
		else if (hitA) { nodeIdx = node.left; }
		else if (hitB) { nodeIdx = node.right; }
		else
		{
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
		}
	}
	return hit;
}

fn isoccluded_tlas( O: vec3f, D: vec3f, rD: vec3f, tmax: f32 ) -> bool
{
	// traverse BVH
	var nodeIdx = 0u;
	var stack: array<u32, TLAS_STACK_SIZE>;
	var stackPtr = 0u;
	loop
	{
		if ((nodeIdx & 0x80000000u) != 0u)
		{
			// process leaf node
			let instCount = (nodeIdx >> 24u) & 127u;
			let firstInst = nodeIdx & 0xffffffu;
			for (var i = 0u; i < instCount; i++)
			{
				let inst = &instances[tlasIdx[firstInst + i]];
				let Oblas = (vec4f( O, 1 ) * inst.invTransform).xyz;
				let Dblas = (vec4f( D, 0 ) * inst.invTransform).xyz;
				let blas = blasDesc[inst.blasIdx];
				if (isoccluded_cwbvh( blas.x, blas.y, Oblas, Dblas, 1 / Dblas, tmax )) { return true; }
			}
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
			continue;
		}
		// child AABB intersection tests
		let node = &tlasNodes[nodeIdx];
		let t1a = (node.lmin - O) * rD;
		let t2a = (node.lmax - O) * rD;
		let t1b = (node.rmin - O) * rD;
		let t2b = (node.rmax - O) * rD;
		let minta = min( t1a, t2a );
		let maxta = max( t1a, t2a );
		let mintb = min( t1b, t2b );
		let maxtb = max( t1b, t2b );
		let tmina = max( max( max( minta.x, minta.y ), minta.z ), 0 );
		let tminb = max( max( max( mintb.x, mintb.y ), mintb.z ), 0 );
		let tmaxa = min( min( min( maxta.x, maxta.y ), maxta.z ), tmax );
		let tmaxb = min( min( min( maxtb.x, maxtb.y ), maxtb.z ), tmax );
		let hitA = tmina <= tmaxa;
		let hitB = tminb <= tmaxb;
		// traverse nearest child first
		if (hitA && hitB)
		{
			let swap = tminb < tmina;
			stack[stackPtr] = select( node.right, node.left, swap );
			stackPtr++;
			nodeIdx = select( node.left, node.right, swap );
		}
		else if (hitA) { nodeIdx = node.left; }
		else if (hitB) { nodeIdx = node.right; }
		else
		{
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
		}
	}
	// no hit found
	return false;
}
