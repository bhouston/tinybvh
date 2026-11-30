// WebGPU example for TinyBVH: a grid of instances, built by TinyBVH in WebAssembly and traced
// with the WGSL kernels in ../../kernels. Before rendering, the kernels are checked against
// the CPU traversal of TinyBVH for a set of random rays.
// Build bvh.js with build.sh, serve the repository root and open this folder.

import createModule from './bvh.js';

const MESH = '../../testdata/bunny.bin'; // triangle count, then three 16-byte vertices per triangle
const GRID = 4, CHECK_RAYS = 1 << 16;
const KERNELS = [ 'traverse_bvh2', 'traverse_cwbvh', 'traverse_tlas' ];
const log = text => ( document.getElementById( 'log' ).textContent = text, console.log( text ) );

// the bindings the kernels expect, the check of the kernels and the renderer
const shader = /* wgsl */`

@group( 0 ) @binding( 0 ) var<storage, read> cwbvhNodes: array<vec4u>;
@group( 0 ) @binding( 1 ) var<storage, read> cwbvhTris: array<vec4u>;
@group( 0 ) @binding( 2 ) var<storage, read> bvhNodes: array<BVHNode>;
@group( 0 ) @binding( 3 ) var<storage, read> bvhTris: array<vec4u>;
@group( 0 ) @binding( 4 ) var<storage, read> tlasNodes: array<BVHNode>;
@group( 0 ) @binding( 5 ) var<storage, read> tlasIdx: array<u32>;
@group( 0 ) @binding( 6 ) var<storage, read> instances: array<Instance>;
@group( 0 ) @binding( 7 ) var<storage, read> blasDesc: array<vec2u>;
@group( 0 ) @binding( 8 ) var<storage, read> verts: array<vec4f>;
@group( 0 ) @binding( 9 ) var<storage, read> rays: array<vec4f>;
@group( 0 ) @binding( 10 ) var<storage, read_write> results: array<u32>;
@group( 0 ) @binding( 11 ) var<uniform> camera: Camera;

struct Camera { eye: vec3f, p0: vec3f, dx: vec3f, dy: vec3f, light: vec3f }

// writes what "scene_trace" of bvh.cpp writes: nearest hit and occlusion in the tlas ..
@compute @workgroup_size( 64 ) fn checkTlas( @builtin( global_invocation_id ) id: vec3u )
{
	let i = id.x;
	let O = rays[i * 2].xyz;
	let D = rays[i * 2 + 1].xyz;
	let tmax = rays[i * 2].w;
	var prim = 0u;
	var inst = 0u;
	let hit = traverse_tlas( O, D, 1 / D, tmax, &prim, &inst );
	results[i * 8] = bitcast<u32>( hit.x );
	results[i * 8 + 1] = bitcast<u32>( hit.y );
	results[i * 8 + 2] = bitcast<u32>( hit.z );
	results[i * 8 + 3] = prim;
	results[i * 8 + 4] = inst;
	results[i * 8 + 5] = u32( isoccluded_tlas( O, D, 1 / D, tmax ) );
}

// .. and the nearest hit in the BVH_GPU of the mesh, which must also be what occludes the ray.
@compute @workgroup_size( 64 ) fn checkBvh2( @builtin( global_invocation_id ) id: vec3u )
{
	let i = id.x;
	let O = rays[i * 2].xyz;
	let D = rays[i * 2 + 1].xyz;
	let tmax = rays[i * 2].w;
	var prim = 0u;
	let hit = traverse_bvh2( 0, 0, O, D, 1 / D, tmax, &prim );
	let occluded = isoccluded_bvh2( 0, 0, O, D, 1 / D, tmax );
	results[i * 8 + 6] = bitcast<u32>( select( hit.x, -1, occluded != ( hit.x < tmax ) ) );
	results[i * 8 + 7] = prim;
}

@vertex fn vs( @builtin( vertex_index ) i: u32 ) -> @builtin( position ) vec4f
{
	return vec4f( f32( i & 1 ) * 4 - 1, f32( i >> 1 ) * 4 - 1, 0, 1 );
}

@fragment fn fs( @builtin( position ) p: vec4f ) -> @location( 0 ) vec4f
{
	let O = camera.eye;
	let D = normalize( camera.p0 + p.x * camera.dx + p.y * camera.dy - O );
	var prim = 0u;
	var inst = 0u;
	let hit = traverse_tlas( O, D, 1 / D, 1e30, &prim, &inst );
	if (hit.x == 1e30) { return vec4f( 0.1, 0.12, 0.15, 1 ); }
	// shade: the instance transform is a translation here, so the normal needs none
	let v0 = verts[prim * 3].xyz;
	var N = normalize( cross( verts[prim * 3 + 1].xyz - v0, verts[prim * 3 + 2].xyz - v0 ) );
	if (dot( N, D ) > 0) { N = -N; }
	let I = O + hit.x * D + 1e-3 * N;
	let L = normalize( camera.light );
	let lit = max( dot( N, L ), 0 ) * f32( !isoccluded_tlas( I, L, 1 / L, 1e30 ) );
	return vec4f( vec3f( 0.15 + 0.85 * lit ) * ( 0.5 + 0.5 * N ), 1 );
}
`;

async function main() {

	const adapter = await navigator.gpu?.requestAdapter();
	if ( ! adapter ) return log( 'WebGPU is not available.' );

	// the fragment shader reads seven storage buffers, the check eight
	const device = await adapter.requestDevice( { requiredLimits: {
		maxStorageBuffersPerShaderStage: 8,
		maxStorageBuffersInFragmentStage: adapter.limits.maxStorageBuffersInFragmentStage,
	} } );

	// build the scene
	const module = await createModule();
	const mesh = await ( await fetch( MESH ) ).arrayBuffer();
	const triCount = new Uint32Array( mesh, 0, 1 )[ 0 ];
	module.HEAPU8.set( new Uint8Array( mesh, 4, triCount * 48 ), module._scene_alloc( triCount ) );
	const buildStart = performance.now();
	module._scene_build( triCount, GRID );
	const buildMs = performance.now() - buildStart;

	// upload: scene_data( 0..8 ) are the bindings 0..8
	const data = i => module.HEAPU8.subarray( module._scene_data( i ), module._scene_data( i ) + module._scene_size( i ) );
	const makeBuffer = ( bytes, usage = GPUBufferUsage.STORAGE ) => {

		const buffer = device.createBuffer( { size: Math.ceil( bytes.byteLength / 4 ) * 4, usage: usage | GPUBufferUsage.COPY_DST } );
		device.queue.writeBuffer( buffer, 0, bytes );
		return buffer;

	};

	const buffers = Array.from( { length: 9 }, ( _, i ) => makeBuffer( data( i ) ) );
	const [ minX, minY, minZ, maxX, maxY, maxZ ] = new Float32Array( data( 9 ).slice().buffer );
	const center = [ ( minX + maxX ) / 2, ( minY + maxY ) / 2, ( minZ + maxZ ) / 2 ];
	const radius = Math.hypot( maxX - minX, maxY - minY, maxZ - minZ ) / 2;

	const code = ( await Promise.all( KERNELS.map( async name => ( await fetch( `../../kernels/${ name }.wgsl` ) ).text() ) ) ).join( '\n' ) + shader;
	const shaderModule = device.createShaderModule( { code } );
	const bindGroup = ( pipeline, entries ) => device.createBindGroup( {
		layout: pipeline.getBindGroupLayout( 0 ),
		entries: Object.entries( entries ).map( ( [ binding, buffer ] ) => ( { binding: Number( binding ), resource: { buffer } } ) ),
	} );

	// Check the kernels: random rays from around the scene to points in it, some of them shortened.
	const rays = new Float32Array( CHECK_RAYS * 8 );
	const random = ( s => () => ( s = ( Math.imul( s, 1664525 ) + 1013904223 ) >>> 0 ) / 2 ** 32 )( 1 );
	for ( let i = 0; i < CHECK_RAYS; i ++ ) {

		const O = center.map( c => c + ( random() - 0.5 ) * radius * 3 );
		const D = [ minX + random() * ( maxX - minX ) - O[ 0 ], minY + random() * ( maxY - minY ) - O[ 1 ], minZ + random() * ( maxZ - minZ ) - O[ 2 ] ];
		const length = Math.hypot( ...D );
		rays.set( [ ...O, i % 4 ? 1e30 : radius, ...D.map( d => d / length ), 0 ], i * 8 );

	}

	const rayBuffer = makeBuffer( rays );
	const resultBuffer = device.createBuffer( { size: CHECK_RAYS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC } );
	const readBuffer = device.createBuffer( { size: CHECK_RAYS * 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
	const encoder = device.createCommandEncoder();
	const pass = encoder.beginComputePass();
	for ( const [ entryPoint, bindings ] of [[ 'checkTlas', [ 0, 1, 4, 5, 6, 7 ]], [ 'checkBvh2', [ 2, 3 ]]] ) {

		const pipeline = await device.createComputePipelineAsync( { layout: 'auto', compute: { module: shaderModule, entryPoint } } );
		pass.setPipeline( pipeline );
		pass.setBindGroup( 0, bindGroup( pipeline, { ...Object.fromEntries( bindings.map( i => [ i, buffers[ i ] ] ) ), 9: rayBuffer, 10: resultBuffer } ) );
		pass.dispatchWorkgroups( CHECK_RAYS / 64 );

	}

	pass.end();
	encoder.copyBufferToBuffer( resultBuffer, 0, readBuffer, 0, CHECK_RAYS * 32 );
	device.queue.submit( [ encoder.finish() ] );
	await readBuffer.mapAsync( GPUMapMode.READ );
	const gpu = new Uint32Array( readBuffer.getMappedRange() );
	const gpuFloat = new Float32Array( gpu.buffer );

	const rayPtr = module._malloc( rays.byteLength ), cpuPtr = module._malloc( CHECK_RAYS * 32 );
	module.HEAPF32.set( rays, rayPtr / 4 );
	module._scene_trace( rayPtr, cpuPtr, CHECK_RAYS );
	const cpu = module.HEAPU32.subarray( cpuPtr / 4, cpuPtr / 4 + CHECK_RAYS * 8 );
	const cpuFloat = module.HEAPF32.subarray( cpuPtr / 4, cpuPtr / 4 + CHECK_RAYS * 8 );

	// A ray may graze an edge or meet two triangles at the same distance, where float rounding
	// decides; so distances are compared with a tolerance, and primitives only reported.
	const near = ( a, b ) => Math.abs( a - b ) <= 1e-4 * Math.max( 1, Math.abs( b ) );
	let hits = 0, wrongT = 0, wrongPrim = 0, wrongOccluded = 0, wrongBvh2 = 0;
	for ( let i = 0; i < CHECK_RAYS * 8; i += 8 ) {

		hits += cpuFloat[ i ] < rays[ i + 3 ];
		wrongT += ! near( gpuFloat[ i ], cpuFloat[ i ] );
		wrongPrim += gpu[ i + 3 ] !== cpu[ i + 3 ] || gpu[ i + 4 ] !== cpu[ i + 4 ];
		wrongOccluded += gpu[ i + 5 ] !== cpu[ i + 5 ];
		wrongBvh2 += ! near( gpuFloat[ i + 6 ], cpuFloat[ i + 6 ] );

	}

	const check = { rays: CHECK_RAYS, hits, wrongT, wrongPrim, wrongOccluded, wrongBvh2 };
	const info = `${ triCount } triangles x ${ GRID ** 3 } instances, built in ${ buildMs.toFixed( 0 ) } ms\n` +
		`check against the CPU, ${ CHECK_RAYS } rays, ${ hits } hits: ${ wrongT } distances, ${ wrongPrim } primitives, ` +
		`${ wrongOccluded } occlusion results and ${ wrongBvh2 } BVH_GPU distances differ`;
	log( info );

	// render
	const canvas = document.querySelector( 'canvas' );
	const context = canvas.getContext( 'webgpu' );
	const format = navigator.gpu.getPreferredCanvasFormat();
	context.configure( { device, format } );
	const pipeline = await device.createRenderPipelineAsync( {
		layout: 'auto',
		vertex: { module: shaderModule, entryPoint: 'vs' },
		fragment: { module: shaderModule, entryPoint: 'fs', targets: [ { format } ] },
	} );
	const cameraBuffer = device.createBuffer( { size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	const renderGroup = bindGroup( pipeline, { ...Object.fromEntries( [ 0, 1, 4, 5, 6, 7, 8 ].map( i => [ i, buffers[ i ] ] ) ), 11: cameraBuffer } );

	const sub = ( a, b ) => a.map( ( v, i ) => v - b[ i ] );
	const cross = ( a, b ) => [ a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ], a[ 2 ] * b[ 0 ] - a[ 0 ] * b[ 2 ], a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ] ];
	const normalize = a => a.map( v => v / Math.hypot( ...a ) );
	let frames = 0, last = performance.now();
	const frame = time => {

		// orbit the scene: p0 is the top left of the view plane, dx and dy step one pixel
		const angle = time * 2e-4;
		const eye = [ center[ 0 ] + Math.sin( angle ) * radius * 1.6, center[ 1 ] + radius * 0.5, center[ 2 ] + Math.cos( angle ) * radius * 1.6 ];
		const forward = normalize( sub( center, eye ) );
		const right = normalize( cross( forward, [ 0, 1, 0 ] ) );
		const up = cross( right, forward );
		const { width, height } = canvas;
		const dx = right.map( v => v * 1.2 / width ), dy = up.map( v => - v * 1.2 / width );
		const p0 = eye.map( ( v, i ) => v + forward[ i ] - dx[ i ] * width / 2 - dy[ i ] * height / 2 );
		device.queue.writeBuffer( cameraBuffer, 0, new Float32Array( [ ...eye, 0, ...p0, 0, ...dx, 0, ...dy, 0, 1, 2, 1.5, 0 ] ) );

		const encoder = device.createCommandEncoder();
		const pass = encoder.beginRenderPass( { colorAttachments: [ { view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' } ] } );
		pass.setPipeline( pipeline );
		pass.setBindGroup( 0, renderGroup );
		pass.draw( 3 );
		pass.end();
		device.queue.submit( [ encoder.finish() ] );

		if ( ++ frames === 60 ) {

			document.getElementById( 'log' ).textContent = `${ info }\n${ ( 60000 / ( time - last ) ).toFixed( 0 ) } fps`;
			frames = 0, last = time;

		}

		requestAnimationFrame( frame );

	};

	requestAnimationFrame( frame );
	window.checkResult = check; // for automated runs

}

main();
