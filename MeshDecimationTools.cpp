#include "MeshDecimationTools.h"

#include <string.h>
#include <stdlib.h>
#include <float.h>

//
// References:
// - Michael Herf. 2001. Radix Tricks. https://stereopsis.com/radix.html
// - P. Ganestam, R. Barringer, M. Doggett, and T. Akenine-Möller. 2015. Bonsai: Rapid Bounding Volume Hierarchy Generation using Mini Trees.
// - JACOB HAYDEL, ANDREW KENSLER, ERIK BRUNVAND, CEM YUKSEL. 2026. Memory-Efficient Bounding Volume Hierarchies with Merged Nodes for Hardware Ray Tracing.
// - Sean Eron Anderson. 2005. Bit Twiddling Hacks. https://graphics.stanford.edu/~seander/bithacks.html.
// - Wang Yi. 2021. wyhash32. https://github.com/wangyi-fudan/wyhash/blob/master/wyhash32.h.
//

namespace MeshDecimationToolsInternal
{
using u8  = uint8_t;
using u32 = uint32_t;
using s32 = int32_t;
using u64 = uint64_t;

constexpr static const u32 u32_max = 0xFFFFFFFFu;


template<typename T>
static T* MdtiAllocate(MdtAllocatorCallbacks* alloc, u32 count) {
	return (T*)alloc->reallocate(nullptr, count * sizeof(T), alloc->user_data);
}

template<typename T>
static T* MdtiReallocate(MdtAllocatorCallbacks* alloc, T* old_memory_block, u32 count) {
	return (T*)alloc->reallocate(old_memory_block, count * sizeof(T), alloc->user_data);
}

template<typename T>
static T* MdtiAllocateMemset(MdtAllocatorCallbacks* alloc, u32 count, u8 pattern = 0) {
	auto* result = (T*)alloc->reallocate(nullptr, count * sizeof(T), alloc->user_data);
	memset(result, pattern, count * sizeof(T));
	return result;
}

static void MdtiDeallocate(MdtAllocatorCallbacks* alloc, void* memory_block) {
	alloc->reallocate(memory_block, 0, alloc->user_data);
}

static void* MdtiDefaultAllocatorCallback(void* old_memory_block, u64 size_bytes, void*) {
	if (size_bytes != 0) return realloc(old_memory_block, size_bytes);
	free(old_memory_block);
	return nullptr;
}

static MdtAllocatorCallbacks MdtiInitializeAllocator(const MdtSystemCallbacks* callbacks) {
	MdtAllocatorCallbacks alloc = {};
	if (callbacks != nullptr && callbacks->heap_allocator.reallocate != nullptr) {
		alloc = callbacks->heap_allocator;
	} else {
		alloc.reallocate = &MdtiDefaultAllocatorCallback;
	}
	return alloc;
}


//
// Based on wyhash32 by Wang Yi (public domain).
// https://github.com/wangyi-fudan/wyhash/blob/master/wyhash32.h
//
static void MdtiWyMix32(u32& a, u32& b) {
	u64 c = (u64)(a ^ 0x53C5CA59u) * (u64)(b ^ 0x74743C1Bu);
	a = (u32)(c >>  0);
	b = (u32)(c >> 32);
}

static u32 MdtiWyHash32x3(u32 a, u32 b, u32 c) {
	MdtiWyMix32(a, b);
	a ^= c;
	b ^= c;
	MdtiWyMix32(a, b);
	return a ^ b;
}

struct MdtiHashTable32 {
	u32* data = nullptr;
	u32 capacity = 0;
	u32 count    = 0;
};


struct MdtiAabb3 {
	MdtVector3 min;
	MdtVector3 max;
};

struct MdtiVector3u {
	u32 x = 0;
	u32 y = 0;
	u32 z = 0;
};

//
// Based on "Bit Twiddling Hacks" By Sean Eron Anderson
// https://graphics.stanford.edu/~seander/bithacks.html
//
static u32 MdtiRoundUpToPowerOfTwo(u32 v) {
	v -= 1u;
	v |= v >> 1u;
	v |= v >> 2u;
	v |= v >> 4u;
	v |= v >> 8u;
	v |= v >> 16u;
	return v + 1u;
}

static u32 MdtiDivideAndRoundUp(u32 numerator, u32 denominator) {
	return (numerator + denominator - 1) / denominator;
}

static u32 MdtiMax(u32 lh, u32 rh) {
	return lh > rh ? lh : rh;
}

static float MdtiMax(float lh, float rh) {
	return lh > rh ? lh : rh;
}

static MdtVector3 MdtiVectorMax(const MdtVector3& lh, const MdtVector3& rh) {
	MdtVector3 result;
	result.x = lh.x > rh.x ? lh.x : rh.x;
	result.y = lh.y > rh.y ? lh.y : rh.y;
	result.z = lh.z > rh.z ? lh.z : rh.z;
	return result;
}

static MdtVector3 MdtiVectorMin(const MdtVector3& lh, const MdtVector3& rh) {
	MdtVector3 result;
	result.x = lh.x < rh.x ? lh.x : rh.x;
	result.y = lh.y < rh.y ? lh.y : rh.y;
	result.z = lh.z < rh.z ? lh.z : rh.z;
	return result;
}

static MdtVector3 operator* (const MdtVector3& lh, float rh) {
	return MdtVector3{ lh.x * rh, lh.y * rh, lh.z * rh };
}

static MdtVector3 operator+ (const MdtVector3& lh, const MdtVector3& rh) {
	return MdtVector3{ lh.x + rh.x, lh.y + rh.y, lh.z + rh.z };
}

static MdtVector3 operator- (const MdtVector3& lh, const MdtVector3& rh) {
	return MdtVector3{ lh.x - rh.x, lh.y - rh.y, lh.z - rh.z };
}


struct alignas(64) MdtiMesh {
	float* vertices = nullptr;
	u32*   indices  = nullptr;
	u32*   vertex_to_position_index = nullptr;
	u32    vertex_count        = 0;
	u32    triangle_count      = 0;
	u32    vertex_stride_bytes = 0;
	u32    padding[6] = {};
};

static MdtVector3& MdtiLoadPosition(float* vertices, u32 vertex_stride_bytes, u32 index) {
	return *(MdtVector3*)((u8*)vertices + index * vertex_stride_bytes);
}

static u32 MdtiComputePositionHash(u32* p) {
	u32 x = p[0];
	u32 y = p[1];
	u32 z = p[2];
	
	x = x == 0x80000000u ? 0 : x;
	y = y == 0x80000000u ? 0 : y;
	z = z == 0x80000000u ? 0 : z;
	return MdtiWyHash32x3(x, y, z);
}

static u32 MdtiHashTableAddVertex32(MdtiHashTable32& table, float* vertices, u32 vertex_stride_bytes, u32 vertex_index) {
	u32 mask = table.capacity - 1;
	u32 hash = MdtiComputePositionHash((u32*)&MdtiLoadPosition(vertices, vertex_stride_bytes, vertex_index));
	
	auto p0 = MdtiLoadPosition(vertices, vertex_stride_bytes, vertex_index);
	for (u32 psl = 0, index = hash & mask; psl <= mask; psl += 1, index = (index + psl) & mask) {
		u32 existing_index = table.data[index];
		if (existing_index == u32_max) {
			table.count += 1;
			table.data[index] = vertex_index;
			return vertex_index;
		}
		
		auto p1 = MdtiLoadPosition(vertices, vertex_stride_bytes, existing_index);
		if (p0.x == p1.x && p0.y == p1.y && p0.z == p1.z) {
			return existing_index;
		}
	}
	
	return u32_max;
}


static MdtiMesh MdtiCreateMesh(MdtAllocatorCallbacks* alloc, const MdtTriangleMeshDesc& source_mesh_desc) {
	MDT_PROFILER_SCOPE("MdtiCreateMesh");
	
	u32 source_vertex_count = 0;
	u32 source_index_count  = 0;
	for (u32 geometry_index = 0; geometry_index < source_mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = source_mesh_desc.geometry_descs[geometry_index];
		source_vertex_count += geometry_desc.vertex_count;
		source_index_count  += geometry_desc.index_count;
	}
	MDT_ASSERT((source_mesh_desc.vertex_stride_bytes % sizeof(float)) == 0);
	
	
	MdtiMesh mesh = {};
	mesh.vertices            = MdtiAllocate<float>(alloc, source_vertex_count * (source_mesh_desc.vertex_stride_bytes / sizeof(float)));
	mesh.indices             = MdtiAllocate<u32>(alloc, source_index_count);
	mesh.vertex_count        = source_vertex_count;
	mesh.vertex_stride_bytes = source_mesh_desc.vertex_stride_bytes;
	mesh.vertex_to_position_index = MdtiAllocate<u32>(alloc, source_vertex_count);
	
	for (u32 geometry_index = 0, result_vertex_offset = 0; geometry_index < source_mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = source_mesh_desc.geometry_descs[geometry_index];
		
		memcpy((u8*)mesh.vertices + result_vertex_offset * mesh.vertex_stride_bytes, geometry_desc.vertices, geometry_desc.vertex_count * mesh.vertex_stride_bytes);
		result_vertex_offset += geometry_desc.vertex_count;
	}
	
	
	MdtiHashTable32 hash_table;
	hash_table.capacity = MdtiRoundUpToPowerOfTwo(mesh.vertex_count * 100u / 75u);
	hash_table.data  = MdtiAllocateMemset<u32>(alloc, hash_table.capacity, 0xFF);
	hash_table.count = 0;
	
	for (u32 i = 0; i < mesh.vertex_count; i += 1) {
		mesh.vertex_to_position_index[i] = MdtiHashTableAddVertex32(hash_table, mesh.vertices, mesh.vertex_stride_bytes, i);
	}
	MdtiDeallocate(alloc, hash_table.data);
	
	
	u32 result_index_offset = 0;
	for (u32 geometry_index = 0; geometry_index < source_mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = source_mesh_desc.geometry_descs[geometry_index];
		
		for (u32 i = 0; i < geometry_desc.index_count; i += 3) {
			u32 i0 = geometry_desc.indices[i + 0];
			u32 i1 = geometry_desc.indices[i + 1];
			u32 i2 = geometry_desc.indices[i + 2];
			
			u32 pi0 = mesh.vertex_to_position_index[i0];
			u32 pi1 = mesh.vertex_to_position_index[i1];
			u32 pi2 = mesh.vertex_to_position_index[i2];
			
			if (pi0 != pi1 && pi1 != pi2 && pi2 != pi0) {
				mesh.indices[result_index_offset++] = i0;
				mesh.indices[result_index_offset++] = i1;
				mesh.indices[result_index_offset++] = i2;
			}
		}
	}
	mesh.triangle_count = (result_index_offset / 3);
	
	
	return mesh;
}

struct MdtiMeshlet {
	MdtVector3 aabb_min;
	MdtVector3 aabb_max;
	
	MdtErrorMetric current_level_error_metric;
	u32 current_level_meshlet_group_index = 0;
	
	u32 geometry_index = 0;
	
	u32 begin_vertex_indices_index    = 0;
	u32 end_vertex_indices_index    = 0;
	
	u32 begin_meshlet_triangles_index = 0;
	u32 end_meshlet_triangles_index = 0;
};

struct MdtiMeshletGroup {
	MdtErrorMetric error_metric;
};

struct MdtiPreviousClodLevel {
	u32*              meshlet_group_prefix_sum = nullptr;
	MdtiMeshletGroup* meshlet_groups           = nullptr;
	u32               meshlet_group_count      = 0;
	u32               meshlet_count            = 0;
	u32               base_meshlet_group_index = 0;
};

struct MdtiClodBuildContext {
	u32* meshlet_group_meshlet_indices     = nullptr;
	u32* meshlet_group_meshlet_prefix_sum  = nullptr;
	u32* meshlet_group_triangle_prefix_sum = nullptr;
	
	u32* meshlet_triangles_prefix_sum      = nullptr;
	u32* meshlet_vertex_indices_prefix_sum = nullptr;
	
	u32*                meshlet_triangle_indices = nullptr;
	MdtMeshletTriangle* meshlet_triangles        = nullptr;
	u32*                meshlet_vertex_indices   = nullptr;
	
	MdtiMeshletGroup* meshlet_groups = nullptr;
	MdtiMeshlet*      meshlets       = nullptr;
	
	u32 meshlet_group_count        = 0;
	u32 meshlet_count              = 0;
	u32 meshlet_triangle_count     = 0;
	u32 meshlet_vertex_index_count = 0;
};

struct MdtiMeshletBuildTriangleRange {
	u32 offset = 0;
	u32 count  = 0;
};

struct MdtiMeshletAdjacency {
	u32 meshlet_index       = 0;
	u32 shared_vertex_count = 0;
};

static void MdtiRadixSortComputePrefixSum(u32* prefix_sum_begin, u32* prefix_sum_end) {
	u32 prefix_sum = 0;
	for (; prefix_sum_begin != prefix_sum_end; prefix_sum_begin += 1) {
		u32 count = *prefix_sum_begin;
		*prefix_sum_begin = prefix_sum;
		prefix_sum += count;
	}
}

static void MdtiRadixSortFirstPass(u32* codes, u32* result_order, u32* prefix_sum, u32 offset, u32 count) {
	for (u32 i = 0; i < count; i += 1) {
		u32 new_index = prefix_sum[codes[i + offset] & 0x7FF]++;
		result_order[new_index] = i + offset;
	}
}

static void MdtiRadixSortPass(u32* codes, u32* source_order, u32* result_order, u32* prefix_sum, u32 offset, u32 count) {
	for (u32 i = 0; i < count; i += 1) {
		u32 order_i = source_order[i];
		u32 new_index = prefix_sum[(codes[order_i] >> offset) & 0x7FF]++;
		result_order[new_index] = order_i;
	}
}

static void MdtiRadixSort32(u32* codes, u32* order, u32* order_swap, u32 offset, u32 count) {
	order      += offset;
	order_swap += offset;
	
	u32 prefix_sum[1024 * 5] = {};
	for (u32 i = 0; i < count; i += 1) {
		u32 code = codes[i + offset];
		prefix_sum[((code >>  0) & 0x7FF) + 0]    += 1;
		prefix_sum[((code >> 11) & 0x7FF) + 2048] += 1;
		prefix_sum[((code >> 22)        ) + 4096] += 1;
	}
	
	MdtiRadixSortComputePrefixSum(prefix_sum +    0, prefix_sum + 2048);
	MdtiRadixSortComputePrefixSum(prefix_sum + 2048, prefix_sum + 4096);
	MdtiRadixSortComputePrefixSum(prefix_sum + 4096, prefix_sum + 5120);
	
	MdtiRadixSortFirstPass(codes, order, prefix_sum, offset, count);
	MdtiRadixSortPass(codes, order, order_swap, prefix_sum + 2048, 11, count);
	MdtiRadixSortPass(codes, order_swap, order, prefix_sum + 4096, 22, count);
}

static void MdtiClearVertexUsageMask(u8* is_vertex_used, const u32* meshlet_vertex_indices, u32 meshlet_vertex_count) {
	for (u32 vertex_index = 0; vertex_index < meshlet_vertex_count; vertex_index += 1) {
		is_vertex_used[meshlet_vertex_indices[vertex_index]] = 0xFF;
	}
}

static void MdtiAddTriangleToMeshlet(const u32* indices, u32 triangle_index, u32 target_triangle_count, u32 target_vertex_count, u8* is_vertex_used, u32* meshlet_vertex_indices, u32& meshlet_triangle_count, u32& meshlet_vertex_count, u32& meshlet_count) {
	u32 i0 = indices[triangle_index * 3 + 0];
	u32 i1 = indices[triangle_index * 3 + 1];
	u32 i2 = indices[triangle_index * 3 + 2];
	
	u8 is_used_0 = is_vertex_used[i0];
	u8 is_used_1 = is_vertex_used[i1];
	u8 is_used_2 = is_vertex_used[i2];
	
	u32 new_vertex_count = (is_used_0 == 0xFF ? 1u : 0u) + (is_used_1 == 0xFF ? 1u : 0u) + (is_used_2 == 0xFF ? 1u : 0u);
	if (meshlet_triangle_count + 1 > target_triangle_count || meshlet_vertex_count + new_vertex_count > target_vertex_count) {
		MdtiClearVertexUsageMask(is_vertex_used, meshlet_vertex_indices, meshlet_vertex_count);
		meshlet_vertex_count   = 0;
		meshlet_triangle_count = 0;
		meshlet_count         += 1;
		
		is_used_0 = 0xFF;
		is_used_1 = 0xFF;
		is_used_2 = 0xFF;
	}
	
	if (is_used_0 == 0xFF) { is_used_0 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_0] = i0; is_vertex_used[i0] = is_used_0; }
	if (is_used_1 == 0xFF) { is_used_1 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_1] = i1; is_vertex_used[i1] = is_used_1; }
	if (is_used_2 == 0xFF) { is_used_2 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_2] = i2; is_vertex_used[i2] = is_used_2; }
	
	meshlet_triangle_count += 1;
}

static float MdtiComputeSharedVertexCountFraction(MdtiMeshletAdjacency* meshlet_adjacency, u32* meshlet_adjacency_prefix_sum, u32* meshlet_group_indices, u32 meshlet_index, u32 meshlet_group_index) {
	u32 shared_vertex_count = 0;
	u32 total_vertex_count  = 0;
	
	u32 begin_meshlet_index = meshlet_index ? meshlet_adjacency_prefix_sum[meshlet_index - 1] : 0;
	u32 end_meshlet_index   = meshlet_adjacency_prefix_sum[meshlet_index];
	
	for (u32 j = begin_meshlet_index; j < end_meshlet_index; j += 1) {
		auto adjacency = meshlet_adjacency[j];
		
		if (meshlet_group_indices[adjacency.meshlet_index] == meshlet_group_index) {
			shared_vertex_count += adjacency.shared_vertex_count;
		}
		total_vertex_count += adjacency.shared_vertex_count;
	}
	
	return total_vertex_count != 0 ? (float)shared_vertex_count / (float)total_vertex_count : 0.f;
};


static void MdtiBuildMeshlets(const MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, const MdtiPreviousClodLevel& previous_level, u32 target_triangle_count, u32 target_vertex_count, MdtiClodBuildContext& context) {
	MDT_PROFILER_SCOPE("MdtiBuildMeshlets");
	
	u32 triangle_count = mesh.triangle_count;
	
	context.meshlet_triangles_prefix_sum      = MdtiAllocate<u32>(alloc, triangle_count);
	context.meshlet_vertex_indices_prefix_sum = MdtiAllocate<u32>(alloc, triangle_count);
	context.meshlet_triangles                 = MdtiAllocate<MdtMeshletTriangle>(alloc, triangle_count);
	context.meshlet_triangle_indices          = MdtiAllocate<u32>(alloc, triangle_count);
	context.meshlet_vertex_indices            = MdtiAllocate<u32>(alloc, triangle_count * 3);
	
	u8* is_vertex_used   = MdtiAllocateMemset<u8>(alloc, mesh.vertex_count, 0xFF);
	auto* triangle_aabbs = MdtiAllocate<MdtiAabb3>(alloc, triangle_count);
	u32* build_scratch_0 = MdtiAllocate<u32>(alloc, triangle_count);
	u32* build_scratch_1 = MdtiAllocate<u32>(alloc, triangle_count);
	u32* build_scratch_2 = MdtiAllocate<u32>(alloc, triangle_count);
	u32* build_scratch_3 = MdtiAllocate<u32>(alloc, triangle_count);
	u32* build_scratch_4 = MdtiAllocate<u32>(alloc, triangle_count);
	
	
	// Sort triangles once and then reuse the ordering information
	// as in "Bonsai: Rapid Bounding Volume Hierarchy Generation using Mini Trees".
	for (u32 i = 0; i < triangle_count; i += 1) {
		u32 i0 = mesh.indices[i * 3 + 0];
		u32 i1 = mesh.indices[i * 3 + 1];
		u32 i2 = mesh.indices[i * 3 + 2];
		
		auto& p0 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, i0);
		auto& p1 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, i1);
		auto& p2 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, i2);
		
		auto aabb_min = MdtiVectorMin(p0, MdtiVectorMin(p1, p2));
		auto aabb_max = MdtiVectorMax(p0, MdtiVectorMax(p1, p2));
		auto aabb_center = (aabb_min * 0.5f) + (aabb_max * 0.5f);
		
		auto& triangle_aabb = triangle_aabbs[i];
		triangle_aabb.min = aabb_min;
		triangle_aabb.max = aabb_max;
		
		MdtiVector3u sort_keys;
		memcpy(&sort_keys, &aabb_center, sizeof(MdtVector3));
		
		// See for reference: https://stereopsis.com/radix.html
		sort_keys.x ^= (u32)((-(s32)(sort_keys.x >> 31)) | 0x80000000);
		sort_keys.y ^= (u32)((-(s32)(sort_keys.y >> 31)) | 0x80000000);
		sort_keys.z ^= (u32)((-(s32)(sort_keys.z >> 31)) | 0x80000000);
		
		build_scratch_1[i] = sort_keys.x;
		build_scratch_2[i] = sort_keys.y;
		build_scratch_3[i] = sort_keys.z;
	}
	
	
	for (u32 meshlet_group_index = 0, begin_triangle_index = 0; meshlet_group_index < previous_level.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = previous_level.meshlet_group_prefix_sum ? previous_level.meshlet_group_prefix_sum[meshlet_group_index] : triangle_count;
		auto meshlet_group_range = MdtiMeshletBuildTriangleRange{ begin_triangle_index, end_triangle_index - begin_triangle_index };
		
		// TODO: Build meshlets for each geometry separately.
		MdtiRadixSort32(build_scratch_1, build_scratch_0, build_scratch_4, meshlet_group_range.offset, meshlet_group_range.count);
		MdtiRadixSort32(build_scratch_2, build_scratch_1, build_scratch_4, meshlet_group_range.offset, meshlet_group_range.count);
		MdtiRadixSort32(build_scratch_3, build_scratch_2, build_scratch_4, meshlet_group_range.offset, meshlet_group_range.count);
		
		begin_triangle_index = end_triangle_index;
	}
	u32* triangle_order[3] = { build_scratch_0, build_scratch_1, build_scratch_2 };
	
	
	u32* meshlet_group_meshlet_prefix_sum  = MdtiAllocate<u32>(alloc, previous_level.meshlet_group_count);
	
	u32* meshlet_vertex_indices   = context.meshlet_vertex_indices;
	auto* meshlet_triangles       = context.meshlet_triangles;
	u32* meshlet_triangle_indices = context.meshlet_triangle_indices;
	
	u32 stack_size = 0;
	MdtiMeshletBuildTriangleRange stack[128];
	
	for (u32 meshlet_group_index = 0, begin_triangle_index = 0; meshlet_group_index < previous_level.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = previous_level.meshlet_group_prefix_sum ? previous_level.meshlet_group_prefix_sum[meshlet_group_index] : triangle_count;
		auto meshlet_group_range = MdtiMeshletBuildTriangleRange{ begin_triangle_index, end_triangle_index - begin_triangle_index };
		
		stack[stack_size++] = meshlet_group_range;
		
		while (stack_size != 0) {
			auto range = stack[--stack_size];
			
			if (range.count <= target_triangle_count) {
				u32 meshlet_vertex_count = 0;
				u32* order = triangle_order[0] + range.offset;
				
				bool is_valid_meshlet = true;
				for (u32 i = 0; i < range.count; i += 1) {
					u32 triangle_index = order[i];
					u32 i0 = mesh.indices[triangle_index * 3 + 0];
					u32 i1 = mesh.indices[triangle_index * 3 + 1];
					u32 i2 = mesh.indices[triangle_index * 3 + 2];
					
					u8 is_used_0 = is_vertex_used[i0];
					u8 is_used_1 = is_vertex_used[i1];
					u8 is_used_2 = is_vertex_used[i2];
					
					u32 new_vertex_count = (is_used_0 == 0xFF ? 1u : 0u) + (is_used_1 == 0xFF ? 1u : 0u) + (is_used_2 == 0xFF ? 1u : 0u);
					if (meshlet_vertex_count + new_vertex_count > target_vertex_count) {
						is_valid_meshlet = false;
						break;
					}
					
					if (is_used_0 == 0xFF) { is_used_0 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_0] = i0; is_vertex_used[i0] = is_used_0; }
					if (is_used_1 == 0xFF) { is_used_1 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_1] = i1; is_vertex_used[i1] = is_used_1; }
					if (is_used_2 == 0xFF) { is_used_2 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_2] = i2; is_vertex_used[i2] = is_used_2; }
					
					meshlet_triangles[i] = { is_used_0, is_used_1, is_used_2 };
					meshlet_triangle_indices[i] = triangle_index;
				}
				MdtiClearVertexUsageMask(is_vertex_used, meshlet_vertex_indices, meshlet_vertex_count);
				
				
				if (is_valid_meshlet) {
					u32 meshlet_index = context.meshlet_count++;
					meshlet_vertex_indices   += meshlet_vertex_count;
					meshlet_triangles        += range.count;
					meshlet_triangle_indices += range.count;
					
					context.meshlet_triangles_prefix_sum[meshlet_index]      = (u32)(meshlet_triangles      - context.meshlet_triangles);
					context.meshlet_vertex_indices_prefix_sum[meshlet_index] = (u32)(meshlet_vertex_indices - context.meshlet_vertex_indices);
					continue;
				}
			}
			
			
			auto full_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
			auto full_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
			
			// Use the number of meshlets on each side of the split to compute SAH instead of the number of triangles
			// as in "Memory-Efficient Bounding Volume Hierarchies with Merged Nodes for Hardware Ray Tracing". 
			// This heuristic is expensive, so only switch to it when we're close to the leaves of the tree.
			bool use_meshlet_count_for_sah = range.count <= target_triangle_count * MDT_MESHLET_GROUP_SIZE;
			
			u32 split_axis  = 0;
			u32 split_index = 0;
			float split_sah = FLT_MAX;
			for (u32 axis = 0; axis < 3; axis += 1) {
				u32* order = triangle_order[axis] + range.offset;
				float* right_sweep_sah = (float*)(build_scratch_3 + range.offset);
				
				u32 right_meshlet_vertex_count   = 0;
				u32 right_meshlet_triangle_count = 0;
				u32 right_meshlet_count          = 0;
				
				auto right_sweep_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
				auto right_sweep_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
				for (u32 i = 1; i < range.count; i += 1) {
					u32 index = range.count - i - 1;
					u32 triangle_index = order[index + 1];
					
					auto& triangle_aabb = triangle_aabbs[triangle_index];
					right_sweep_min = MdtiVectorMin(right_sweep_min, triangle_aabb.min);
					right_sweep_max = MdtiVectorMax(right_sweep_max, triangle_aabb.max);
					
					if (use_meshlet_count_for_sah) {
						MdtiAddTriangleToMeshlet(mesh.indices, triangle_index, target_triangle_count, target_vertex_count, is_vertex_used, meshlet_vertex_indices, right_meshlet_triangle_count, right_meshlet_vertex_count, right_meshlet_count);
					} else {
						right_meshlet_count += 1;
					}
					
					auto extent = right_sweep_max - right_sweep_min;
					right_sweep_sah[index] = (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x) * (float)(right_meshlet_count + (right_meshlet_triangle_count ? 1u : 0u));
				}
				MdtiClearVertexUsageMask(is_vertex_used, meshlet_vertex_indices, right_meshlet_vertex_count);
				
				
				u32 left_meshlet_vertex_count   = 0;
				u32 left_meshlet_triangle_count = 0;
				u32 left_meshlet_count          = 0;
				
				auto left_sweep_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
				auto left_sweep_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
				for (u32 index = 0; index < range.count - 1; index += 1) {
					u32 triangle_index = order[index];
					
					auto& triangle_aabb = triangle_aabbs[triangle_index];
					left_sweep_min = MdtiVectorMin(left_sweep_min, triangle_aabb.min);
					left_sweep_max = MdtiVectorMax(left_sweep_max, triangle_aabb.max);
					
					if (use_meshlet_count_for_sah) {
						MdtiAddTriangleToMeshlet(mesh.indices, triangle_index, target_triangle_count, target_vertex_count, is_vertex_used, meshlet_vertex_indices, left_meshlet_triangle_count, left_meshlet_vertex_count, left_meshlet_count);
					} else {
						left_meshlet_count += 1;
					}
					
					auto extent = left_sweep_max - left_sweep_min;
					float left_sah = (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x) * (float)(left_meshlet_count + (left_meshlet_triangle_count ? 1u : 0u));
					
					float right_sah = right_sweep_sah[index];
					float total_sah = left_sah + right_sah;
					
					if (split_sah > total_sah) {
						split_sah = total_sah;
						split_axis = axis;
						split_index = index + 1;
					}
				}
				MdtiClearVertexUsageMask(is_vertex_used, meshlet_vertex_indices, left_meshlet_vertex_count);
				
				
				full_aabb_min = MdtiVectorMin(full_aabb_min, MdtiVectorMin(left_sweep_min, right_sweep_min));
				full_aabb_max = MdtiVectorMax(full_aabb_max, MdtiVectorMax(left_sweep_max, right_sweep_max));
			}
			
			if (split_index == 0 || split_index == range.count - 1) {
				auto extent = full_aabb_max - full_aabb_min;
				float axis_length[3] = { extent.x, extent.y, extent.z };
				
				split_axis  = 0;
				split_index = range.count / 2;
				split_sah   = axis_length[0];
				for (u32 axis = 1; axis < 3; axis += 1) {
					if (split_sah < axis_length[axis]) {
						split_sah = axis_length[axis];
						split_axis = axis;
					}
				}
			}
			
			
			// Make sure we don't clobber build_scratch_3 outside the [begin_triangle_index, end_triangle_index) range of DWORDs.
			u8* is_right_side = (u8*)(build_scratch_3 + begin_triangle_index) - begin_triangle_index;
			u32* split_order = triangle_order[split_axis] + range.offset;
			
			for (u32 i = 0; i < split_index; i += 1) {
				is_right_side[split_order[i]] = 0;
			}
			
			for (u32 i = split_index; i < range.count; i += 1) {
				is_right_side[split_order[i]] = 1;
			}
			
			for (u32 axis = 0; axis < 3; axis += 1) {
				if (axis == split_axis) continue;
				u32* order = triangle_order[axis] + range.offset;
				u32* scratch_order = build_scratch_4 + range.offset;
				
				u32 left_offset  = 0;
				u32 right_offset = split_index;
				for (u32 i = 0; i < range.count; i += 1) {
					u32 triangle_index = order[i];
					u32 output_index = is_right_side[triangle_index] ? right_offset++ : left_offset++;
					scratch_order[output_index] = triangle_index;
				}
				
				memcpy(order, scratch_order, range.count * sizeof(u32));
			}
			
			
			// TODO: Handle overflow.
			MDT_ASSERT(stack_size + 2 <= 128);
			stack[stack_size++] = { range.offset, split_index };
			stack[stack_size++] = { range.offset + split_index, range.count - split_index };
		}
		
		begin_triangle_index = end_triangle_index;
		meshlet_group_meshlet_prefix_sum[meshlet_group_index] = context.meshlet_count;
	}
	
	context.meshlet_triangle_count     = (u32)(meshlet_triangles      - context.meshlet_triangles);
	context.meshlet_vertex_index_count = (u32)(meshlet_vertex_indices - context.meshlet_vertex_indices);
	
	context.meshlets = MdtiAllocate<MdtiMeshlet>(alloc, context.meshlet_count);
	
	u32 begin_vertex_indices_index    = 0;
	for (u32 meshlet_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		
		auto meshlet_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
		auto meshlet_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
		
		for (u32 j = begin_vertex_indices_index; j < end_vertex_indices_index; j += 1) {
			u32 index = context.meshlet_vertex_indices[j];
			
			auto& position = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, index);
			meshlet_aabb_min = MdtiVectorMin(meshlet_aabb_min, position);
			meshlet_aabb_max = MdtiVectorMax(meshlet_aabb_max, position);
		}
		
		auto& meshlet = context.meshlets[meshlet_index];
		meshlet.aabb_min = meshlet_aabb_min;
		meshlet.aabb_max = meshlet_aabb_max;
		
		meshlet.current_level_error_metric.aabb_min = meshlet_aabb_min;
		meshlet.current_level_error_metric.aabb_max = meshlet_aabb_max;
		meshlet.current_level_error_metric.error    = 0.f;
		meshlet.current_level_meshlet_group_index   = u32_max;
		
		meshlet.geometry_index = 0; // TODO: Build meshlets for each geometry separately.
		
		begin_vertex_indices_index = end_vertex_indices_index;
	}
	
	if (previous_level.meshlet_groups != nullptr) {
		u32 begin_meshlet_index = 0;
		for (u32 meshlet_group_index = 0; meshlet_group_index < previous_level.meshlet_group_count; meshlet_group_index += 1) {
			u32 end_meshlet_index = meshlet_group_meshlet_prefix_sum[meshlet_group_index];
			
			auto& source_meshlet_group = previous_level.meshlet_groups[meshlet_group_index];
			for (u32 meshlet_index = begin_meshlet_index; meshlet_index < end_meshlet_index; meshlet_index += 1) {
				auto& meshlet = context.meshlets[meshlet_index];
				meshlet.current_level_error_metric        = source_meshlet_group.error_metric;
				meshlet.current_level_meshlet_group_index = meshlet_group_index + previous_level.base_meshlet_group_index;
			}
			
			begin_meshlet_index = end_meshlet_index;
		}
	}
	
	MdtiDeallocate(alloc, meshlet_group_meshlet_prefix_sum);
	MdtiDeallocate(alloc, build_scratch_4);
	MdtiDeallocate(alloc, build_scratch_3);
	MdtiDeallocate(alloc, build_scratch_2);
	MdtiDeallocate(alloc, build_scratch_1);
	MdtiDeallocate(alloc, build_scratch_0);
	MdtiDeallocate(alloc, triangle_aabbs);
	MdtiDeallocate(alloc, is_vertex_used);
}

static void MdtiBuildMeshletGroups(const MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, MdtiClodBuildContext& context) {
	MDT_PROFILER_SCOPE("MdtiBuildMeshletGroups");
	
	u32* meshlet_list_around_vertex_prefix_sum = MdtiAllocateMemset<u32>(alloc, mesh.vertex_count);
	for (u32 meshlet_index = 0, begin_vertex_indices_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		
		for (u32 i = begin_vertex_indices_index; i < end_vertex_indices_index; i += 1) {
			u32 index = context.meshlet_vertex_indices[i];
			meshlet_list_around_vertex_prefix_sum[index] += 1;
		}
		begin_vertex_indices_index = end_vertex_indices_index;
	}
	
	u32 meshlet_list_prefix_sum = 0;
	u8* is_vertex_used = MdtiAllocate<u8>(alloc, mesh.vertex_count);
	for (u32 i = 0; i < mesh.vertex_count; i += 1) {
		u32 count = meshlet_list_around_vertex_prefix_sum[i];
		meshlet_list_around_vertex_prefix_sum[i] = meshlet_list_prefix_sum;
		
		// If there is just one meshlet accessing a vertex, we can skip it.
		is_vertex_used[i]        = count > 1u ? 1u    : 0u;
		meshlet_list_prefix_sum += count > 1u ? count : 0u;
	}
	
	u32* meshlet_list_around_vertex = MdtiAllocate<u32>(alloc, meshlet_list_prefix_sum);
	for (u32 meshlet_index = 0, begin_vertex_indices_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		
		for (u32 i = begin_vertex_indices_index; i < end_vertex_indices_index; i += 1) {
			u32 index = context.meshlet_vertex_indices[i];
			if (is_vertex_used[index] != 0) {
				meshlet_list_around_vertex[meshlet_list_around_vertex_prefix_sum[index]++] = meshlet_index;
			}
		}
		begin_vertex_indices_index = end_vertex_indices_index;
	}
	MdtiDeallocate(alloc, is_vertex_used);
	
	
	u32 max_meshlet_adjacency_count = 0;
	for (u32 meshlet_index = 0, begin_vertex_indices_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		
		for (u32 i = begin_vertex_indices_index; i < end_vertex_indices_index; i += 1) {
			u32 index = context.meshlet_vertex_indices[i];
			
			u32 begin_meshlet_index = index ? meshlet_list_around_vertex_prefix_sum[index - 1] : 0;
			u32 end_meshlet_index   = meshlet_list_around_vertex_prefix_sum[index];
			
			// Subtract one because we always filter out other_meshlet_index == meshlet_index.
			max_meshlet_adjacency_count += MdtiMax(end_meshlet_index - begin_meshlet_index, 1u) - 1u;
		}
		begin_vertex_indices_index = end_vertex_indices_index;
	}
	
	
	auto* meshlet_adjacency = MdtiAllocateMemset<MdtiMeshletAdjacency>(alloc, max_meshlet_adjacency_count);
	u32* meshlet_adjacency_index = MdtiAllocateMemset<u32>(alloc, context.meshlet_count, 0xFF);
	u32* meshlet_adjacency_prefix_sum = MdtiAllocate<u32>(alloc, context.meshlet_count);
	u32 meshlet_adjacency_count = 0;
	
	for (u32 meshlet_index = 0, begin_vertex_indices_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		
		u32 begin_meshlet_adjacency_index = meshlet_adjacency_count;
		for (u32 i = begin_vertex_indices_index; i < end_vertex_indices_index; i += 1) {
			u32 index = context.meshlet_vertex_indices[i];
			
			u32 begin_meshlet_index = index ? meshlet_list_around_vertex_prefix_sum[index - 1] : 0;
			u32 end_meshlet_index   = meshlet_list_around_vertex_prefix_sum[index];
			
			for (u32 j = begin_meshlet_index; j < end_meshlet_index; j += 1) {
				u32 other_meshlet_index = meshlet_list_around_vertex[j];
				if (other_meshlet_index == meshlet_index) continue;
				
				u32 adjacency_index = meshlet_adjacency_index[other_meshlet_index];
				if (adjacency_index == u32_max) adjacency_index = meshlet_adjacency_count++;
				MDT_ASSERT(meshlet_adjacency_count <= max_meshlet_adjacency_count);
				
				meshlet_adjacency_index[other_meshlet_index] = adjacency_index;
				meshlet_adjacency[adjacency_index].meshlet_index = other_meshlet_index;
				meshlet_adjacency[adjacency_index].shared_vertex_count += 1;
			}
		}
		u32 end_meshlet_adjacency_index = meshlet_adjacency_count;
		
		for (u32 i = begin_meshlet_adjacency_index; i < end_meshlet_adjacency_index; i += 1) {
			meshlet_adjacency_index[meshlet_adjacency[i].meshlet_index] = u32_max;
		}
		meshlet_adjacency_prefix_sum[meshlet_index] = end_meshlet_adjacency_index;
		
		begin_vertex_indices_index = end_vertex_indices_index;
	}
	
	MdtiDeallocate(alloc, meshlet_list_around_vertex);
	MdtiDeallocate(alloc, meshlet_list_around_vertex_prefix_sum);
	
	
	u32 max_meshlet_group_count = MdtiDivideAndRoundUp(context.meshlet_count, MDT_MESHLET_GROUP_SIZE / 2);
	u32* meshlet_group_indices            = meshlet_adjacency_index;
	u32* meshlet_group_meshlet_indices    = MdtiAllocate<u32>(alloc, context.meshlet_count);
	u32* meshlet_group_meshlet_prefix_sum = MdtiAllocate<u32>(alloc, max_meshlet_group_count);
	
	u32 meshlet_group_size = 0;
	u32* meshlet_group_meshlets = meshlet_group_meshlet_indices;
	
	u32 meshlet_group_count = 0;
	u32 seed_meshlet_index  = 0;
	while (seed_meshlet_index < context.meshlet_count) {
		while (meshlet_group_indices[seed_meshlet_index] != u32_max && seed_meshlet_index < context.meshlet_count) {
			seed_meshlet_index += 1;
		}
		
		if (seed_meshlet_index < context.meshlet_count) {
			meshlet_group_meshlets[meshlet_group_size++] = seed_meshlet_index;
			meshlet_group_indices[seed_meshlet_index] = meshlet_group_count;
		}
		
		while (meshlet_group_size < MDT_MESHLET_GROUP_SIZE) {
			float max_shared_vertex_count_fraction = 0.f;
			u32 best_meshlet_index = u32_max;
			
			for (u32 i = 0; i < meshlet_group_size; i += 1) {
				u32 meshlet_index = meshlet_group_meshlets[i];
				
				u32 begin_meshlet_index = meshlet_index ? meshlet_adjacency_prefix_sum[meshlet_index - 1] : 0;
				u32 end_meshlet_index   = meshlet_adjacency_prefix_sum[meshlet_index];
				
				for (u32 j = begin_meshlet_index; j < end_meshlet_index; j += 1) {
					auto adjacency = meshlet_adjacency[j];
					if (meshlet_group_indices[adjacency.meshlet_index] != u32_max) continue;
					
					float shared_vertex_count_fraction = MdtiComputeSharedVertexCountFraction(meshlet_adjacency, meshlet_adjacency_prefix_sum, meshlet_group_indices, adjacency.meshlet_index, meshlet_group_count);
					if (max_shared_vertex_count_fraction < shared_vertex_count_fraction) {
						max_shared_vertex_count_fraction = shared_vertex_count_fraction;
						best_meshlet_index = adjacency.meshlet_index;
					}
				}
			}
			
			if (best_meshlet_index != u32_max) {
				meshlet_group_meshlets[meshlet_group_size++] = best_meshlet_index;
				meshlet_group_indices[best_meshlet_index] = meshlet_group_count;
			} else {
				break;
			}
		}
		
		if (meshlet_group_size >= MDT_MESHLET_GROUP_SIZE / 2 || (seed_meshlet_index >= context.meshlet_count && meshlet_group_size != 0)) {
			MDT_ASSERT(meshlet_group_count < max_meshlet_group_count);
			meshlet_group_meshlets += meshlet_group_size;
			meshlet_group_meshlet_prefix_sum[meshlet_group_count++] = (u32)(meshlet_group_meshlets - meshlet_group_meshlet_indices);
			meshlet_group_size = 0;
		}
	}
	MDT_ASSERT(meshlet_group_size == 0);
	
	MdtiDeallocate(alloc, meshlet_adjacency_prefix_sum);
	MdtiDeallocate(alloc, meshlet_adjacency_index);
	MdtiDeallocate(alloc, meshlet_adjacency);
	
	
	context.meshlet_group_count              = meshlet_group_count;
	context.meshlet_group_meshlet_indices    = meshlet_group_meshlet_indices;
	context.meshlet_group_meshlet_prefix_sum = meshlet_group_meshlet_prefix_sum;
	context.meshlet_groups                   = MdtiAllocate<MdtiMeshletGroup>(alloc, meshlet_group_count);
	
	u32 begin_meshlet_index = 0;
	for (u32 meshlet_group_index = 0; meshlet_group_index < meshlet_group_count; meshlet_group_index += 1) {
		u32 end_meshlet_index = meshlet_group_meshlet_prefix_sum[meshlet_group_index];
		
		auto meshlet_group_error_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
		auto meshlet_group_error_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
		float meshlet_group_max_error = 0.f;
		
		for (u32 i = begin_meshlet_index; i < end_meshlet_index; i += 1) {
			auto& meshlet = context.meshlets[meshlet_group_meshlet_indices[i]];
			
			meshlet_group_error_aabb_min = MdtiVectorMin(meshlet_group_error_aabb_min, meshlet.current_level_error_metric.aabb_min);
			meshlet_group_error_aabb_max = MdtiVectorMax(meshlet_group_error_aabb_max, meshlet.current_level_error_metric.aabb_max);
			meshlet_group_max_error      = MdtiMax(meshlet_group_max_error, meshlet.current_level_error_metric.error);
		}
		
		auto& meshlet_group = context.meshlet_groups[meshlet_group_index];
		meshlet_group.error_metric.aabb_min = meshlet_group_error_aabb_min;
		meshlet_group.error_metric.aabb_max = meshlet_group_error_aabb_max;
		meshlet_group.error_metric.error    = meshlet_group_max_error;
		
		begin_meshlet_index = end_meshlet_index;
	}
	
	context.meshlet_group_meshlet_indices    = meshlet_group_meshlet_indices;
	context.meshlet_group_meshlet_prefix_sum = meshlet_group_meshlet_prefix_sum;
}

static void MdtiSortTrianglesByMeshletGroup(MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, MdtiClodBuildContext& context) {
	MDT_PROFILER_SCOPE("MdtiSortMeshletGroupTriangles");
	
	u32* indices = MdtiAllocate<u32>(alloc, mesh.triangle_count * 3);
	u32* meshlet_group_triangle_prefix_sum = MdtiAllocate<u32>(alloc, context.meshlet_group_count);
	
	u32 output_triangle_index = 0;
	u32 begin_meshlet_index   = 0;
	for (u32 meshlet_group_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_meshlet_index = context.meshlet_group_meshlet_prefix_sum[meshlet_group_index];
		
		for (u32 i = begin_meshlet_index; i < end_meshlet_index; i += 1) {
			u32 meshlet_index = context.meshlet_group_meshlet_indices[i];
			
			u32 begin_triangle_index = meshlet_index ? context.meshlet_triangles_prefix_sum[meshlet_index - 1] : 0;
			u32 end_triangle_index   = context.meshlet_triangles_prefix_sum[meshlet_index];
			
			for (u32 j = begin_triangle_index; j < end_triangle_index; j += 1, output_triangle_index += 1) {
				u32 triangle_index = context.meshlet_triangle_indices[j];
				indices[output_triangle_index * 3 + 0] = mesh.indices[triangle_index * 3 + 0];
				indices[output_triangle_index * 3 + 1] = mesh.indices[triangle_index * 3 + 1];
				indices[output_triangle_index * 3 + 2] = mesh.indices[triangle_index * 3 + 2];
			}
		}
		meshlet_group_triangle_prefix_sum[meshlet_group_index] = output_triangle_index;
		
		begin_meshlet_index = end_meshlet_index;
	}
	context.meshlet_group_triangle_prefix_sum = meshlet_group_triangle_prefix_sum;
	
	MdtiDeallocate(alloc, context.meshlet_triangle_indices);
	context.meshlet_triangle_indices = nullptr;
	
	MdtiDeallocate(alloc, mesh.indices);
	mesh.indices = indices;
}

static void MdtiDecimateMesh(MdtiMesh& mesh, MdtiClodBuildContext& context, u32 level_of_detail_index) {
	MDT_PROFILER_SCOPE("MdtiDecimateMesh");
	
	u32 begin_triangle_index = 0;
	for (u32 meshlet_group_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = context.meshlet_group_triangle_prefix_sum[meshlet_group_index];
		
		for (u32 triangle_index = begin_triangle_index; triangle_index < end_triangle_index; triangle_index += 2) {
			mesh.indices[triangle_index * 3 + 0] = u32_max;
			mesh.indices[triangle_index * 3 + 1] = u32_max;
			mesh.indices[triangle_index * 3 + 2] = u32_max;
		}
		
		auto& meshlet_group = context.meshlet_groups[meshlet_group_index];
		meshlet_group.error_metric.error = MdtiMax(meshlet_group.error_metric.error, (float)(level_of_detail_index + 1) * 0.125f);
		
		begin_triangle_index = end_triangle_index;
	}
}

static void MdtiCompactMesh(MdtiMesh& mesh, MdtiClodBuildContext& context) {
	MDT_PROFILER_SCOPE("MdtiCompactMesh");
	
	u32 result_index_count = 0;
	u32 begin_triangle_index = 0;
	for (u32 meshlet_group_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = context.meshlet_group_triangle_prefix_sum[meshlet_group_index];
		
		for (u32 i = begin_triangle_index * 3; i < end_triangle_index * 3; i += 1) {
			u32 index = mesh.indices[i];
			mesh.indices[result_index_count] = index;
			result_index_count += index != u32_max ? 1 : 0;
		}
		context.meshlet_group_triangle_prefix_sum[meshlet_group_index] = (result_index_count / 3);
		
		begin_triangle_index = end_triangle_index;
	}
	mesh.triangle_count = (result_index_count / 3);
}

template<typename T>
static void MdtiReserveOutputArray(MdtAllocatorCallbacks* alloc, T*& memory_block, u32 new_count, u32& capacity) {
	if (new_count > capacity) {
		capacity = new_count * 3 / 2;
		memory_block = MdtiReallocate<T>(alloc, memory_block, capacity);
	}
}

template<typename T>
static void MdtiWriteMeshletOutputArray(T* output_array, T* source_array, u32& output_offset, u32& output_begin_index, u32& output_end_index, u32 begin_index, u32 end_index) {
	u32 count = end_index - begin_index;
	
	output_begin_index = output_offset;
	output_end_index   = output_offset + count;
	
	memcpy(output_array + output_offset, source_array + begin_index, count * sizeof(u32));
	output_offset += count;
}

static void MdtiAppendMeshletVertexIndicesAndTriangles(MdtAllocatorCallbacks* alloc, MdtiClodBuildContext& context, MdtContinuousLodBuildResult& build_result, u32& reserved_meshlet_vertex_index_count, u32& reserved_meshlet_triangle_count) {
	MDT_PROFILER_SCOPE("MdtiAppendMeshletVertexIndicesAndTriangles");
	
	MdtiReserveOutputArray(alloc, build_result.meshlet_vertex_indices, build_result.meshlet_vertex_index_count + context.meshlet_vertex_index_count, reserved_meshlet_vertex_index_count);
	MdtiReserveOutputArray(alloc, build_result.meshlet_triangles,      build_result.meshlet_triangle_count     + context.meshlet_triangle_count,     reserved_meshlet_triangle_count);
	
	u32 begin_vertex_indices_index    = 0;
	u32 begin_meshlet_triangles_index = 0;
	for (u32 meshlet_index = 0; meshlet_index < context.meshlet_count; meshlet_index += 1) {
		u32 end_vertex_indices_index    = context.meshlet_vertex_indices_prefix_sum[meshlet_index];
		u32 end_meshlet_triangles_index = context.meshlet_triangles_prefix_sum[meshlet_index];
		
		auto& meshlet = context.meshlets[meshlet_index];
		MdtiWriteMeshletOutputArray(build_result.meshlet_vertex_indices, context.meshlet_vertex_indices, build_result.meshlet_vertex_index_count, meshlet.begin_vertex_indices_index,    meshlet.end_vertex_indices_index,    begin_vertex_indices_index,    end_vertex_indices_index);
		MdtiWriteMeshletOutputArray(build_result.meshlet_triangles,      context.meshlet_triangles,      build_result.meshlet_triangle_count,     meshlet.begin_meshlet_triangles_index, meshlet.end_meshlet_triangles_index, begin_meshlet_triangles_index, end_meshlet_triangles_index);
		
		begin_vertex_indices_index    = end_vertex_indices_index;
		begin_meshlet_triangles_index = end_meshlet_triangles_index;
	}
}

static void MdtiAppendMeshletsAndMeshletGroups(MdtAllocatorCallbacks* alloc, MdtiClodBuildContext& context, MdtContinuousLodBuildResult& build_result, u32 level_of_detail_index, u32& reserved_meshlet_group_count, u32& reserved_meshlet_count) {
	MDT_PROFILER_SCOPE("MdtiAppendMeshletsAndMeshletGroups");
	
	MdtiReserveOutputArray(alloc, build_result.meshlets,       build_result.meshlet_count       + context.meshlet_count,       reserved_meshlet_count);
	MdtiReserveOutputArray(alloc, build_result.meshlet_groups, build_result.meshlet_group_count + context.meshlet_group_count, reserved_meshlet_group_count);
	
	u32 base_meshlet_group_index = build_result.meshlet_group_count;
	
	u32 begin_meshlet_index = 0;
	for (u32 meshlet_group_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_meshlet_index = context.meshlet_group_meshlet_prefix_sum[meshlet_group_index];
		
		auto& src_meshlet_group = context.meshlet_groups[meshlet_group_index];
		auto& dst_meshlet_group = build_result.meshlet_groups[build_result.meshlet_group_count++];
		
		auto meshlet_group_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
		auto meshlet_group_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
		
		dst_meshlet_group.begin_meshlet_index = build_result.meshlet_count;
		for (u32 i = begin_meshlet_index; i < end_meshlet_index; i += 1) {
			auto& src_meshlet = context.meshlets[context.meshlet_group_meshlet_indices[i]];
			auto& dst_meshlet = build_result.meshlets[build_result.meshlet_count++];
			
			meshlet_group_aabb_min = MdtiVectorMin(meshlet_group_aabb_min, src_meshlet.aabb_min);
			meshlet_group_aabb_max = MdtiVectorMax(meshlet_group_aabb_max, src_meshlet.aabb_max);
			
			dst_meshlet.aabb_min                          = src_meshlet.aabb_min;
			dst_meshlet.aabb_max                          = src_meshlet.aabb_max;
			dst_meshlet.current_level_error_metric        = src_meshlet.current_level_error_metric;
			dst_meshlet.current_level_meshlet_group_index = src_meshlet.current_level_meshlet_group_index;
			dst_meshlet.coarser_level_error_metric        = src_meshlet_group.error_metric;
			dst_meshlet.coarser_level_meshlet_group_index = base_meshlet_group_index + meshlet_group_index;
			dst_meshlet.begin_vertex_indices_index        = src_meshlet.begin_vertex_indices_index;
			dst_meshlet.end_vertex_indices_index          = src_meshlet.end_vertex_indices_index;
			dst_meshlet.begin_meshlet_triangles_index     = src_meshlet.begin_meshlet_triangles_index;
			dst_meshlet.end_meshlet_triangles_index       = src_meshlet.end_meshlet_triangles_index;
			dst_meshlet.geometry_index                    = src_meshlet.geometry_index;
		}
		dst_meshlet_group.end_meshlet_index = build_result.meshlet_count;
		
		dst_meshlet_group.aabb_min              = meshlet_group_aabb_min;
		dst_meshlet_group.aabb_max              = meshlet_group_aabb_max;
		dst_meshlet_group.error_metric          = src_meshlet_group.error_metric;
		dst_meshlet_group.level_of_detail_index = level_of_detail_index;
		
		begin_meshlet_index = end_meshlet_index;
	}
}

static bool MdtiIsLastLevelOfDetail(const MdtiMesh& mesh, const MdtContinuousLodBuildInputs* inputs, const MdtiClodBuildContext& context, const MdtiPreviousClodLevel& previous_level, u32 level_of_detail_index) {
	return 
		(level_of_detail_index + 1 == MDT_MAX_CLOD_LEVEL_COUNT) ||
		(mesh.triangle_count <= inputs->meshlet_target_triangle_count) ||
		(previous_level.meshlet_count == context.meshlet_count);
}

static void MdtiFinilizeLastLevelOfDetailMeshletGroups(MdtiClodBuildContext& context) {
	for (u32 meshlet_group_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		context.meshlet_groups[meshlet_group_index].error_metric.error = FLT_MAX;
	}
}

} // namespace MeshDecimationToolsInternal


void MdtBuildContinuousLod(const MdtContinuousLodBuildInputs* inputs, MdtContinuousLodBuildResult* result, const MdtSystemCallbacks* callbacks) {
	using namespace MeshDecimationToolsInternal;
	
	auto alloc = MdtiInitializeAllocator(callbacks);
	auto mesh = MdtiCreateMesh(&alloc, inputs->mesh);
	
	MdtContinuousLodBuildResult build_result = {};
	build_result.levels = MdtiAllocateMemset<MdtContinuousLodLevel>(&alloc, MDT_MAX_CLOD_LEVEL_COUNT);
	
	u32 reserved_meshlet_group_count        = 0;
	u32 reserved_meshlet_count              = 0;
	u32 reserved_meshlet_vertex_index_count = 0;
	u32 reserved_meshlet_triangle_count     = 0;
	
	MdtiPreviousClodLevel previous_level = {};
	previous_level.meshlet_group_count = 1;
	
	for (u32 level_of_detail_index = 0; level_of_detail_index < MDT_MAX_CLOD_LEVEL_COUNT; level_of_detail_index += 1) {
		auto& level = build_result.levels[build_result.level_count++];
		level.begin_meshlet_groups_index = build_result.meshlet_group_count;
		level.begin_meshlets_index       = build_result.meshlet_count;
		
		MdtiClodBuildContext context = {};
		MdtiBuildMeshlets(mesh, &alloc, previous_level, inputs->meshlet_target_triangle_count, inputs->meshlet_target_vertex_count, context);
		MdtiBuildMeshletGroups(mesh, &alloc, context);
		MdtiAppendMeshletVertexIndicesAndTriangles(&alloc, context, build_result, reserved_meshlet_vertex_index_count, reserved_meshlet_triangle_count);
		MdtiSortTrianglesByMeshletGroup(mesh, &alloc, context);
		bool is_last_level_of_detail = MdtiIsLastLevelOfDetail(mesh, inputs, context, previous_level, level_of_detail_index);
		if (is_last_level_of_detail == false) {
			MdtiDecimateMesh(mesh, context, level_of_detail_index);
			MdtiCompactMesh(mesh, context);
		} else {
			MdtiFinilizeLastLevelOfDetailMeshletGroups(context);
		}
		MdtiAppendMeshletsAndMeshletGroups(&alloc, context, build_result, level_of_detail_index, reserved_meshlet_group_count, reserved_meshlet_count);
		
		level.end_meshlet_groups_index = build_result.meshlet_group_count;
		level.end_meshlets_index       = build_result.meshlet_count;
		
		MdtiDeallocate(&alloc, context.meshlet_group_meshlet_indices);
		MdtiDeallocate(&alloc, context.meshlet_group_meshlet_prefix_sum);
		MdtiDeallocate(&alloc, context.meshlet_triangles_prefix_sum);
		MdtiDeallocate(&alloc, context.meshlet_vertex_indices_prefix_sum);
		MdtiDeallocate(&alloc, context.meshlets);
		MdtiDeallocate(&alloc, context.meshlet_vertex_indices);
		MdtiDeallocate(&alloc, context.meshlet_triangles);
		MdtiDeallocate(&alloc, previous_level.meshlet_groups);
		MdtiDeallocate(&alloc, previous_level.meshlet_group_prefix_sum);
		
		previous_level.meshlet_groups           = context.meshlet_groups;
		previous_level.meshlet_group_prefix_sum = context.meshlet_group_triangle_prefix_sum;
		previous_level.meshlet_group_count      = context.meshlet_group_count;
		previous_level.base_meshlet_group_index = level.begin_meshlet_groups_index;
		
		if (is_last_level_of_detail) break;
	}
	MdtiDeallocate(&alloc, previous_level.meshlet_groups);
	MdtiDeallocate(&alloc, previous_level.meshlet_group_prefix_sum);
	
	build_result.vertices     = mesh.vertices;
	build_result.vertex_count = mesh.vertex_count;
	
	*result = build_result;
	
	MdtiDeallocate(&alloc, mesh.indices);
	MdtiDeallocate(&alloc, mesh.vertex_to_position_index);
}

void MdtFreeContinuousLodBuildResult(const MdtContinuousLodBuildResult* result, const MdtSystemCallbacks* callbacks) {
	using namespace MeshDecimationToolsInternal;
	
	auto alloc = MdtiInitializeAllocator(callbacks);
	MdtiDeallocate(&alloc, result->meshlet_groups);
	MdtiDeallocate(&alloc, result->meshlets);
	MdtiDeallocate(&alloc, result->meshlet_vertex_indices);
	MdtiDeallocate(&alloc, result->meshlet_triangles);
	MdtiDeallocate(&alloc, result->vertices);
	MdtiDeallocate(&alloc, result->levels);
}


void MdtBuildDiscreteLod(const MdtDiscreteLodBuildInputs* /*inputs*/, MdtDiscreteLodBuildResult* /*result*/, const MdtSystemCallbacks* /*callbacks*/) {
	
}

void MdtFreeDiscreteLodBuildResult(const MdtDiscreteLodBuildResult* /*result*/, const MdtSystemCallbacks* /*callbacks*/) {
	
}
