// ============================================================================
//
//        T R A V E R S E _ C W B V H   ( W G S L )
//
// ============================================================================

// WebGPU port of traverse_cwbvh.cl, for BVH8_CWBVH built without CWBVH_COMPRESSED_TRIS.
// WGSL has no #include: concatenate this file with the shader that uses it, which declares
//
//   @group( .. ) @binding( .. ) var<storage, read> cwbvhNodes: array<vec4u>; // BVH8_CWBVH::bvh8Data
//   @group( .. ) @binding( .. ) var<storage, read> cwbvhTris: array<vec4u>;  // BVH8_CWBVH::bvh8Tris
//
// The buffers hold 16-byte blocks, read as integers and cast to floats where needed, so that the
// packed fields survive the load. 'nodeBase' and 'triBase' are the first block of a BVH in these
// buffers; pass 0 for a single BVH. The hit is returned as t, u, v, with the primitive index in
// 'hitPrim'; t equals the 't' passed in when nothing is hit.

const CWBVH_STACK = 24u;
const CWBVH_SHIFTS = vec4u( 0u, 8u, 16u, 24u );

fn cwbvh_unpack_q8x4( w: u32 ) -> vec4f
{
	// mantissa slot 22..15, exponent 0: 1 + q / 256.
	return bitcast<vec4f>( (vec4u( w << 15u, w << 7u, w >> 1u, w >> 9u ) & vec4u( 0x007F8000u )) | vec4u( 0x3F800000u ) );
}

// hit mask of four of the eight children of a node; 'lo' and 'hi' hold their bounds along the ray.
fn cwbvh_hitmask4( meta4: u32, octinv4: u32, lo: vec3u, hi: vec3u, idir: vec3f, orig: vec3f, tmax: f32 ) -> u32
{
	let is_inner4 = (meta4 & (meta4 << 1u)) & 0x10101010u;
	let inner_mask4 = (is_inner4 << 4u) - (is_inner4 >> 4u);
	let bit_index4 = (meta4 ^ (octinv4 & inner_mask4)) & 0x1F1F1F1Fu;
	let child_bits4 = (meta4 >> 5u) & 0x07070707u;
	let tminx4 = cwbvh_unpack_q8x4( lo.x ) * idir.x + orig.x;
	let tmaxx4 = cwbvh_unpack_q8x4( hi.x ) * idir.x + orig.x;
	let tminy4 = cwbvh_unpack_q8x4( lo.y ) * idir.y + orig.y;
	let tmaxy4 = cwbvh_unpack_q8x4( hi.y ) * idir.y + orig.y;
	let tminz4 = cwbvh_unpack_q8x4( lo.z ) * idir.z + orig.z;
	let tmaxz4 = cwbvh_unpack_q8x4( hi.z ) * idir.z + orig.z;
	let cmin = max( max( max( tminx4, tminy4 ), tminz4 ), vec4f( 0 ) );
	let cmax = min( min( min( tmaxx4, tmaxy4 ), tmaxz4 ), vec4f( tmax ) );
	let bits = ((vec4u( child_bits4 ) >> CWBVH_SHIFTS) & vec4u( 255u )) << ((vec4u( bit_index4 ) >> CWBVH_SHIFTS) & vec4u( 31u ));
	let hits = select( vec4u( 0u ), bits, cmin <= cmax );
	return hits.x | hits.y | hits.z | hits.w;
}

// cwbvh kernel - based on CUDA code by AlanWBFT https://github.com/AlanIWBFT

fn traverse_cwbvh( nodeBase: u32, triBase: u32, O: vec3f, D: vec3f, rD: vec3f, t: f32, hitPrim: ptr<function, u32> ) -> vec3f
{
	// prepare traversal
	var stack: array<u32, CWBVH_STACK>;
	var stackPtr = 0u;
	var uv = vec2f( 0 );
	var tmax = t;
	let neg = rD < vec3f( 0 );
	let octinv4 = (7u - (select( 0u, 4u, D.x < 0 ) | select( 0u, 2u, D.y < 0 ) | select( 0u, 1u, D.z < 0 ))) * 0x1010101u;
	let rDs = rD * 256.0; // per-ray, hoisted out of the node loop.
	var ngroup = vec2u( 0u, 0x80000000u );
	var tgroup = vec2u( 0u );
	var parentNode = 0u;
	loop
	{
		let imask = ngroup.y;
		let child_bit_index = 31u - countLeadingZeros( ngroup.y );
		let child_node_base_index = ngroup.x;
		ngroup.y &= ~(1u << child_bit_index);
		if (ngroup.y > 0x00FFFFFFu && stackPtr < CWBVH_STACK)
		{
			stack[stackPtr] = (parentNode << 8u) | (ngroup.y >> 24u);
			stackPtr++;
		}
		{
			let slot_index = (child_bit_index - 24u) ^ (octinv4 & 255u);
			let relative_index = countOneBits( imask & ~(0xFFFFFFFFu << slot_index) );
			let nodeIndex = child_node_base_index + relative_index;
			let child_node_index = nodeBase + nodeIndex * 5u;
			let n0 = cwbvhNodes[child_node_index];
			let n1 = cwbvhNodes[child_node_index + 1u];
			let n2 = cwbvhNodes[child_node_index + 2u];
			let n3 = cwbvhNodes[child_node_index + 3u];
			let n4 = cwbvhNodes[child_node_index + 4u];
			// n0.w packs three 127-biased quantization exponents plus imask, so each
			// byte is already an IEEE-754 exponent field: (b << 23) is 2^e directly.
			let e4 = n0.w;
			parentNode = nodeIndex;
			ngroup.x = n1.x;
			tgroup = vec2u( n1.y, 0u );
			let idir = bitcast<vec3f>( ((vec3u( e4 ) >> vec3u( 0u, 8u, 16u )) & vec3u( 255u )) << vec3u( 23u ) ) * rDs;
			let orig = (bitcast<vec3f>( n0.xyz ) - O) * rD - idir;
			// first 4, second 4
			let hitmask =
				cwbvh_hitmask4( n1.z, octinv4, select( vec3u( n2.x, n2.z, n3.x ), vec3u( n3.z, n4.x, n4.z ), neg ),
					select( vec3u( n3.z, n4.x, n4.z ), vec3u( n2.x, n2.z, n3.x ), neg ), idir, orig, tmax ) |
				cwbvh_hitmask4( n1.w, octinv4, select( vec3u( n2.y, n2.w, n3.y ), vec3u( n3.w, n4.y, n4.w ), neg ),
					select( vec3u( n3.w, n4.y, n4.w ), vec3u( n2.y, n2.w, n3.y ), neg ), idir, orig, tmax );
			ngroup.y = (hitmask & 0xFF000000u) | (e4 >> 24u);
			tgroup.y = hitmask & 0x00FFFFFFu;
		}
		// process the triangles referenced by the current triangle group
		while (tgroup.y != 0u)
		{
			let triangleIndex = 31u - countLeadingZeros( tgroup.y );
			let triAddr = triBase + tgroup.x + triangleIndex * 3u;
			tgroup.y -= 1u << triangleIndex;
			// Moeller-Trumbore, iquilezles.org version. Tris are stored as 3x16 bytes:
			// two edges plus vertex 0, whose w holds the original primitive index.
			let e1 = bitcast<vec3f>( cwbvhTris[triAddr].xyz );
			let e2 = bitcast<vec3f>( cwbvhTris[triAddr + 1u].xyz );
			let v0 = cwbvhTris[triAddr + 2u];
			let r = cross( D, e1 );
			let f = 1 / dot( e2, r );
			let s = O - bitcast<vec3f>( v0.xyz );
			let u = f * dot( s, r );
			let q = cross( s, e2 );
			let v = f * dot( D, q );
			if (!(u >= 0 && v >= 0 && u + v <= 1)) { continue; }
			let d = f * dot( e1, q );
			if (!(d > 0 && d < tmax)) { continue; }
			uv = vec2f( u, v );
			tmax = d;
			*hitPrim = v0.w;
		}
		if (ngroup.y <= 0x00FFFFFFu)
		{
			if (stackPtr == 0u) { break; }
			// unpack: the node index gives back both missing fields
			stackPtr--;
			let entry = stack[stackPtr];
			parentNode = entry >> 8u;
			let parentAddr = nodeBase + parentNode * 5u;
			ngroup.x = cwbvhNodes[parentAddr + 1u].x;
			ngroup.y = ((entry & 255u) << 24u) | (cwbvhNodes[parentAddr].w >> 24u);
		}
	}
	return vec3f( tmax, uv );
}

fn isoccluded_cwbvh( nodeBase: u32, triBase: u32, O: vec3f, D: vec3f, rD: vec3f, tmax: f32 ) -> bool
{
	// prepare traversal
	var stack: array<u32, CWBVH_STACK>;
	var stackPtr = 0u;
	let neg = rD < vec3f( 0 );
	let octinv4 = (7u - (select( 0u, 4u, D.x < 0 ) | select( 0u, 2u, D.y < 0 ) | select( 0u, 1u, D.z < 0 ))) * 0x1010101u;
	let rDs = rD * 256.0; // per-ray, hoisted out of the node loop.
	var ngroup = vec2u( 0u, 0x80000000u );
	var tgroup = vec2u( 0u );
	var parentNode = 0u;
	loop
	{
		let imask = ngroup.y;
		let child_bit_index = 31u - countLeadingZeros( ngroup.y );
		let child_node_base_index = ngroup.x;
		ngroup.y &= ~(1u << child_bit_index);
		if (ngroup.y > 0x00FFFFFFu && stackPtr < CWBVH_STACK)
		{
			stack[stackPtr] = (parentNode << 8u) | (ngroup.y >> 24u);
			stackPtr++;
		}
		{
			let slot_index = (child_bit_index - 24u) ^ (octinv4 & 255u);
			let relative_index = countOneBits( imask & ~(0xFFFFFFFFu << slot_index) );
			let nodeIndex = child_node_base_index + relative_index;
			let child_node_index = nodeBase + nodeIndex * 5u;
			let n0 = cwbvhNodes[child_node_index];
			let n1 = cwbvhNodes[child_node_index + 1u];
			let n2 = cwbvhNodes[child_node_index + 2u];
			let n3 = cwbvhNodes[child_node_index + 3u];
			let n4 = cwbvhNodes[child_node_index + 4u];
			let e4 = n0.w;
			parentNode = nodeIndex;
			ngroup.x = n1.x;
			tgroup = vec2u( n1.y, 0u );
			let idir = bitcast<vec3f>( ((vec3u( e4 ) >> vec3u( 0u, 8u, 16u )) & vec3u( 255u )) << vec3u( 23u ) ) * rDs;
			let orig = (bitcast<vec3f>( n0.xyz ) - O) * rD - idir;
			let hitmask =
				cwbvh_hitmask4( n1.z, octinv4, select( vec3u( n2.x, n2.z, n3.x ), vec3u( n3.z, n4.x, n4.z ), neg ),
					select( vec3u( n3.z, n4.x, n4.z ), vec3u( n2.x, n2.z, n3.x ), neg ), idir, orig, tmax ) |
				cwbvh_hitmask4( n1.w, octinv4, select( vec3u( n2.y, n2.w, n3.y ), vec3u( n3.w, n4.y, n4.w ), neg ),
					select( vec3u( n3.w, n4.y, n4.w ), vec3u( n2.y, n2.w, n3.y ), neg ), idir, orig, tmax );
			ngroup.y = (hitmask & 0xFF000000u) | (e4 >> 24u);
			tgroup.y = hitmask & 0x00FFFFFFu;
		}
		while (tgroup.y != 0u)
		{
			let triangleIndex = 31u - countLeadingZeros( tgroup.y );
			let triAddr = triBase + tgroup.x + triangleIndex * 3u;
			tgroup.y -= 1u << triangleIndex;
			let e1 = bitcast<vec3f>( cwbvhTris[triAddr].xyz );
			let e2 = bitcast<vec3f>( cwbvhTris[triAddr + 1u].xyz );
			let r = cross( D, e1 );
			let f = 1 / dot( e2, r );
			let s = O - bitcast<vec3f>( cwbvhTris[triAddr + 2u].xyz );
			let u = f * dot( s, r );
			let q = cross( s, e2 );
			let v = f * dot( D, q );
			if (!(u >= 0 && v >= 0 && u + v <= 1)) { continue; }
			let d = f * dot( e1, q );
			if (d > 0 && d < tmax) { return true; }
		}
		if (ngroup.y <= 0x00FFFFFFu)
		{
			if (stackPtr == 0u) { break; }
			stackPtr--;
			let entry = stack[stackPtr];
			parentNode = entry >> 8u;
			let parentAddr = nodeBase + parentNode * 5u;
			ngroup.x = cwbvhNodes[parentAddr + 1u].x;
			ngroup.y = ((entry & 255u) << 24u) | (cwbvhNodes[parentAddr].w >> 24u);
		}
	}
	return false; // no occlusion found.
}
