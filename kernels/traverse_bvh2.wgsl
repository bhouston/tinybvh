// ============================================================================
//
//        T R A V E R S E _ A I L A L A I N E   ( W G S L )
//
// ============================================================================

// WebGPU port of traverse_bvh2.cl, for BVH_GPU. Opacity micro maps are not supported.
// WGSL has no #include: concatenate this file with the shader that uses it, which declares
//
//   @group( .. ) @binding( .. ) var<storage, read> bvhNodes: array<BVHNode>; // BVH_GPU::bvhNode
//   @group( .. ) @binding( .. ) var<storage, read> bvhTris: array<vec4u>;    // BVH_GPU::orderedVerts
//
// 'nodeBase' is the first node of a BVH in bvhNodes and 'triBase' its first 16-byte block in
// bvhTris; pass 0 for a single BVH. The hit is returned as t, u, v, with the primitive index in
// 'hitPrim'; t equals 'tmax' when nothing is hit.

const BVH2_STACK_SIZE = 32u;

struct BVHNode
{
	lmin: vec3f, left: u32,
	lmax: vec3f, right: u32,
	rmin: vec3f, triCount: u32,
	rmax: vec3f, firstTri: u32,
}

fn traverse_bvh2( nodeBase: u32, triBase: u32, O: vec3f, D: vec3f, rD: vec3f, tmax: f32, hitPrim: ptr<function, u32> ) -> vec3f
{
	// "find nearest" ray query using the BVH_GPU format.
	let rO = O * -rD; // precalculate for efficient slab test
	var hit = vec3f( tmax, 0, 0 );
	var nodeIdx = 0u;
	var stack: array<u32, BVH2_STACK_SIZE>;
	var stackPtr = 0u;
	loop
	{
		if ((nodeIdx & 0x80000000u) != 0u)
		{
			let triCount = (nodeIdx >> 24u) & 127u;
			let firstVert = triBase + (nodeIdx & 0xffffffu) * 3u;
			for (var i = 0u; i < triCount; i++)
			{
				let vert0 = bvhTris[firstVert + i * 3u];
				let edge1 = bitcast<vec3f>( bvhTris[firstVert + i * 3u + 1u].xyz );
				let edge2 = bitcast<vec3f>( bvhTris[firstVert + i * 3u + 2u].xyz );
				let h = cross( D, edge2 );
				let f = 1 / dot( edge1, h );
				let s = O - bitcast<vec3f>( vert0.xyz );
				let u = f * dot( s, h );
				let q = cross( s, edge1 );
				let v = f * dot( D, q );
				if (!(u >= 0 && v >= 0 && u + v <= 1)) { continue; }
				let d = f * dot( edge2, q );
				if (!(d > 0 && d < hit.x)) { continue; }
				hit = vec3f( d, u, v );
				*hitPrim = vert0.w;
			}
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
			continue;
		}
		let node = &bvhNodes[nodeBase + nodeIdx];
		let t1a = fma( node.lmin, rD, rO );
		let t2a = fma( node.lmax, rD, rO );
		let t1b = fma( node.rmin, rD, rO );
		let t2b = fma( node.rmax, rD, rO );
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

fn isoccluded_bvh2( nodeBase: u32, triBase: u32, O: vec3f, D: vec3f, rD: vec3f, tmax: f32 ) -> bool
{
	// "any hit" ray query using the BVH_GPU format.
	let rO = O * -rD;
	var nodeIdx = 0u;
	var stack: array<u32, BVH2_STACK_SIZE>;
	var stackPtr = 0u;
	loop
	{
		if ((nodeIdx & 0x80000000u) != 0u)
		{
			let triCount = (nodeIdx >> 24u) & 127u;
			let firstVert = triBase + (nodeIdx & 0xffffffu) * 3u;
			for (var i = 0u; i < triCount; i++)
			{
				let edge1 = bitcast<vec3f>( bvhTris[firstVert + i * 3u + 1u].xyz );
				let edge2 = bitcast<vec3f>( bvhTris[firstVert + i * 3u + 2u].xyz );
				let h = cross( D, edge2 );
				let f = 1 / dot( edge1, h );
				let s = O - bitcast<vec3f>( bvhTris[firstVert + i * 3u].xyz );
				let u = f * dot( s, h );
				let q = cross( s, edge1 );
				let v = f * dot( D, q );
				if (!(u >= 0 && v >= 0 && u + v <= 1)) { continue; }
				let d = f * dot( edge2, q );
				if (d > 0 && d < tmax) { return true; }
			}
			if (stackPtr == 0u) { break; }
			stackPtr--;
			nodeIdx = stack[stackPtr];
			continue;
		}
		let node = &bvhNodes[nodeBase + nodeIdx];
		let t1a = fma( node.lmin, rD, rO );
		let t2a = fma( node.lmax, rD, rO );
		let t1b = fma( node.rmin, rD, rO );
		let t2b = fma( node.rmax, rD, rO );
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
	return false;
}
