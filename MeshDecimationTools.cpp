#include "MeshDecimationTools.h"

#include <string.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>

//
// References:
// - Michael Herf. 2001. Radix Tricks. https://stereopsis.com/radix.html
// - P. Ganestam, R. Barringer, M. Doggett, and T. Akenine-Möller. 2015. Bonsai: Rapid Bounding Volume Hierarchy Generation using Mini Trees.
// - JACOB HAYDEL, ANDREW KENSLER, ERIK BRUNVAND, CEM YUKSEL. 2026. Memory-Efficient Bounding Volume Hierarchies with Merged Nodes for Hardware Ray Tracing.
// - Sean Eron Anderson. 2005. Bit Twiddling Hacks. https://graphics.stanford.edu/~seander/bithacks.html.
// - Wang Yi. 2021. wyhash32. https://github.com/wangyi-fudan/wyhash/blob/master/wyhash32.h.
// - Michael Garland, Paul S. Heckbert. 1997. Surface Simplification Using Quadric Error Metrics.
// - Hugues Hoppe. 1999. New Quadric Metric for Simplifying Meshes with Appearance Attributes.
// - Hugues Hoppe, Steve Marschner. 2000. Efficient Minimization of New Quadric Metric for Simplifying Meshes with Appearance Attributes.
// - Brian Karis, Rune Stubbe, Graham Wihlidal. 2021. Nanite A Deep Dive.
//

#if defined(_MSC_VER)
#define MDTI_RESTRICT __restrict
#else // !defined(_MSC_VER)
#define MDTI_RESTRICT
#endif // !defined(_MSC_VER)

namespace MeshDecimationToolsInternal
{
	
using u8  = uint8_t;
using s8  = int8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using s32 = int32_t;
using u64 = uint64_t;

constexpr static const u32 u16_max = 0xFFFFu;
constexpr static const u32 u32_max = 0xFFFFFFFFu;

constexpr static const float default_geometric_weight    = 0.5f;
constexpr static const float default_edge_quadric_weight = 0.125f;


template<typename T>
static T* MdtiAllocate(MdtAllocatorCallbacks* alloc, u32 count) {
	return (T*)alloc->reallocate(nullptr, count * sizeof(T), alloc->user_data);
}

template<typename T>
static T* MdtiReallocate(MdtAllocatorCallbacks* alloc, T* old_memory_block, u32 count, u32 element_size = sizeof(T)) {
	return (T*)alloc->reallocate(old_memory_block, count * element_size, alloc->user_data);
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

static u32 MdtiWyHash32x2(u32 a, u32 b) {
	MdtiWyMix32(a, b);
	MdtiWyMix32(a, b);
	return a ^ b;
}

struct MdtiPositionHashTable {
	u32* data = nullptr;
	u32 capacity = 0;
	u32 count    = 0;
};

struct MdtiIndexHashTable {
	u16* data = nullptr;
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

//
// Matt Pharr's blog. 2019. Accurate Differences of Products with Kahan's Algorithm.
//
static float MdtiDifferenceOfProducts(float a, float b, float c, float d) {
	float cd = c * d;
	float err = fmaf(c, -d,  cd);
	float dop = fmaf(a,  b, -cd);
	return dop + err;
}

static float MdtiDot(const MdtVector3& lh, const MdtVector3& rh) {
	return lh.x * rh.x + lh.y * rh.y + lh.z * rh.z;
}

static float MdtiLength(const MdtVector3& v) {
	return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

static MdtVector3 MdtiCross(const MdtVector3& lh, const MdtVector3& rh) {
	return MdtVector3{ lh.y * rh.z - lh.z * rh.y, lh.z * rh.x - lh.x * rh.z, lh.x * rh.y - lh.y * rh.x };
}


struct alignas(64) MdtiMesh {
	float* vertices                 = nullptr;
	u32*   indices                  = nullptr;
	u32*   vertex_to_position_index = nullptr;
	u32    vertex_count             = 0;
	u32    triangle_count           = 0;
	u32    vertex_stride_bytes      = 0;
	float* attribute_weights        = nullptr;
	float  geometric_weight         = 1.f;
	u32    padding                  = 0;
	MdtNormalizeVertexAttributes normalize_vertex_attributes = nullptr;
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

static u32 MdtiHashTableAddPosition(MdtiPositionHashTable& table, float* vertices, u32 vertex_stride_bytes, u32 vertex_index) {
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


static MdtiMesh MdtiCreateMesh(MdtAllocatorCallbacks* alloc, const MdtTriangleMeshDesc& mesh_desc) {
	MDT_PROFILER_SCOPE("MdtiCreateMesh");
	
	u32 source_vertex_count = 0;
	u32 source_index_count  = 0;
	for (u32 geometry_index = 0; geometry_index < mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = mesh_desc.geometry_descs[geometry_index];
		source_vertex_count += geometry_desc.vertex_count;
		source_index_count  += geometry_desc.index_count;
	}
	MDT_ASSERT((mesh_desc.vertex_stride_bytes % sizeof(float)) == 0);
	MDT_ASSERT(mesh_desc.vertex_stride_bytes >= sizeof(MdtVector3));
	
	
	MdtiMesh mesh = {};
	mesh.vertices            = MdtiAllocate<float>(alloc, source_vertex_count * (mesh_desc.vertex_stride_bytes / sizeof(float)));
	mesh.indices             = MdtiAllocate<u32>(alloc, source_index_count);
	mesh.vertex_count        = source_vertex_count;
	mesh.vertex_stride_bytes = mesh_desc.vertex_stride_bytes;
	mesh.vertex_to_position_index = MdtiAllocate<u32>(alloc, source_vertex_count);
	mesh.attribute_weights   = mesh_desc.attribute_weights;
	mesh.geometric_weight    = mesh_desc.geometric_weight > FLT_EPSILON ? mesh_desc.geometric_weight : default_geometric_weight;
	mesh.normalize_vertex_attributes = mesh_desc.normalize_vertex_attributes;
	
	for (u32 geometry_index = 0, result_vertex_offset = 0; geometry_index < mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = mesh_desc.geometry_descs[geometry_index];
		
		memcpy((u8*)mesh.vertices + result_vertex_offset * mesh.vertex_stride_bytes, geometry_desc.vertices, geometry_desc.vertex_count * mesh.vertex_stride_bytes);
		result_vertex_offset += geometry_desc.vertex_count;
	}
	
	
	MdtiPositionHashTable hash_table;
	hash_table.capacity = MdtiRoundUpToPowerOfTwo(mesh.vertex_count * 100u / 75u);
	hash_table.data  = MdtiAllocateMemset<u32>(alloc, hash_table.capacity, 0xFF);
	hash_table.count = 0;
	
	for (u32 i = 0; i < mesh.vertex_count; i += 1) {
		mesh.vertex_to_position_index[i] = MdtiHashTableAddPosition(hash_table, mesh.vertices, mesh.vertex_stride_bytes, i);
	}
	MdtiDeallocate(alloc, hash_table.data);
	
	
	u32 result_index_offset = 0;
	for (u32 geometry_index = 0; geometry_index < mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = mesh_desc.geometry_descs[geometry_index];
		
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
	
	u32 begin_vertex_indices_index = 0;
	u32 end_vertex_indices_index   = 0;
	
	u32 begin_meshlet_triangles_index = 0;
	u32 end_meshlet_triangles_index   = 0;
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
	for (u32 prefix_sum = 0; prefix_sum_begin != prefix_sum_end; prefix_sum_begin += 1) {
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


//
// Basic geometric quadric. For reference see [Garland and Heckbert 1997], [Hugues Hoppe 1999].
// Notation is based on [Hugues Hoppe 1999].
//
struct MdtiQuadric {
	//
	// Symmetric matrix A:
	// (a00, a01, a02)
	// (a01, a11, a12)
	// (a02, a12, a22)
	//
	float a00 = 0.f;
	float a11 = 0.f;
	float a22 = 0.f;
	
	float a01 = 0.f;
	float a02 = 0.f;
	float a12 = 0.f;
	
	MdtVector3 b = { 0.f, 0.f, 0.f };
	
	float c = 0.f;
	
	float weight = 0.f;
};
static_assert(sizeof(MdtiQuadric) == sizeof(float) * 11, "Invalid MdtiQuadric size.");

struct MdtiQuadricAttributeGradient {
	MdtVector3 g = { 0.f, 0.f, 0.f };
	float      d = 0.f;
};

struct MdtiQuadricWithAttributes : MdtiQuadric {
	MdtiQuadricAttributeGradient attributes[MDT_MAX_ATTRIBUTE_STRIDE_DWORDS];
};


static void MdtiAccumulateQuadric(MdtiQuadric& MDTI_RESTRICT accumulator, const MdtiQuadric& MDTI_RESTRICT quadric) {
	accumulator.a00 += quadric.a00;
	accumulator.a11 += quadric.a11;
	accumulator.a22 += quadric.a22;
	accumulator.a01 += quadric.a01;
	accumulator.a02 += quadric.a02;
	accumulator.a12 += quadric.a12;
	
	accumulator.b.x += quadric.b.x;
	accumulator.b.y += quadric.b.y;
	accumulator.b.z += quadric.b.z;
	
	accumulator.c += quadric.c;
	accumulator.weight += quadric.weight;
}

static void MdtiAccumulateQuadricWithAttributes(MdtiQuadricWithAttributes& MDTI_RESTRICT accumulator, const MdtiQuadricWithAttributes& MDTI_RESTRICT quadric, u32 attribute_count) {
	MdtiAccumulateQuadric(accumulator, quadric);
	
	for (u32 i = 0; i < attribute_count; i += 1) {
		auto& attribute_accumulator = accumulator.attributes[i];
		auto& attribute_quadric     = quadric.attributes[i];
		
		attribute_accumulator.g.x += attribute_quadric.g.x;
		attribute_accumulator.g.y += attribute_quadric.g.y;
		attribute_accumulator.g.z += attribute_quadric.g.z;
		attribute_accumulator.d   += attribute_quadric.d;
	}
}

static void MdtiComputePlanarQuadric(MdtiQuadric& quadric, const MdtVector3& n, float d, float weight) {
	//
	// For reference see [Hugues Hoppe 1999] Section 3 Previous Quadric Error Metrics.
	//
	// A = n * n^T
	// b = d * n
	// c = d^2
	//
	// (n.x)
	// (n.y) * (n.x, n.y, n.z)
	// (n.z)
	//
	quadric.a00 = (n.x * n.x) * weight;
	quadric.a11 = (n.y * n.y) * weight;
	quadric.a22 = (n.z * n.z) * weight;
	quadric.a01 = (n.x * n.y) * weight;
	quadric.a02 = (n.x * n.z) * weight;
	quadric.a12 = (n.y * n.z) * weight;
	
	quadric.b.x = (n.x * d) * weight;
	quadric.b.y = (n.y * d) * weight;
	quadric.b.z = (n.z * d) * weight;
	
	quadric.c = (d * d) * weight;
	quadric.weight = weight;
}

// Assumes that the quadric edge is (p0, p1)
static void MdtiComputeEdgeQuadric(MdtiQuadric& quadric, const MdtVector3& p0, const MdtVector3& p1, const MdtVector3& p2, float weight) {
	auto p10 = p1 - p0;
	auto p20 = p2 - p0;
	
	auto face_normal_direction = MdtiCross(p10, p20);
	auto normal_direction      = MdtiCross(p10, face_normal_direction);
	auto normal_length         = MdtiLength(normal_direction);
	auto normal                = normal_length < FLT_EPSILON ? normal_direction : normal_direction * (1.f / normal_length);
	auto distance_to_triangle  = -MdtiDot(normal, p1);
	
	MdtiComputePlanarQuadric(quadric, normal, distance_to_triangle, MdtiDot(p10, p10) * weight);
}

static void MdtiComputeFaceQuadricWithAttributes(MdtiQuadricWithAttributes& quadric, const MdtVector3& p0, const MdtVector3& p1, const MdtVector3& p2, float* a0, float* a1, float* a2, const float* attribute_weights, u32 attribute_count) {
	auto p10 = p1 - p0;
	auto p20 = p2 - p0;
	
	auto scaled_normal       = MdtiCross(p10, p20);
	auto twice_triangle_area = MdtiLength(scaled_normal);
	auto n                   = twice_triangle_area < FLT_EPSILON ? scaled_normal : scaled_normal * (1.f / twice_triangle_area);
	
	float weight = twice_triangle_area * 0.5f;
	MdtiComputePlanarQuadric(quadric, n, -MdtiDot(n, p0), weight);
	
	
	//
	// For reference see [Hugues Hoppe 1999] Section 4 New Quadric Error Metric.
	//
	// (p0^T, 1)   (g.x)   (s0);
	// (p1^T, 1) * (g.z) = (s1);
	// (p2^T, 1)   (g.y)   (s2);
	// (n^T,  0)   ( d )   (0);
	//
	// ((p1 - p0)^T)   (g.x)   (s1 - s0)
	// ((p2 - p0)^T) * (g.y) = (s2 - s0)
	// (    n^T    )   (g.z)   (   0   )
	//
	// (p10^T)   (g.x)   (s10)
	// (p20^T) * (g.y) = (s20)
	// ( n^T )   (g.z)   ( 0 )
	//
	// A * x = b
	//
	
	// Compute determinant of a 3x3 matrix A with rows p10, p20, n.
	float det0 = p10.x * MdtiDifferenceOfProducts(p20.y, n.z, p20.z, n.y);
	float det1 = p10.y * MdtiDifferenceOfProducts(p20.z, n.x, p20.x, n.z);
	float det2 = p10.z * MdtiDifferenceOfProducts(p20.x, n.y, p20.y, n.x);
	float determinant = det0 + det1 + det2;
	float determinant_rcp = fabsf(determinant) < FLT_EPSILON ? 0.f : 1.f / determinant;
	
	// Compute first two colums of A^-1.
	float a_inv_00 = MdtiDifferenceOfProducts(p20.y, n.z, p20.z, n.y) * determinant_rcp;
	float a_inv_01 = MdtiDifferenceOfProducts(p10.z, n.y, p10.y, n.z) * determinant_rcp;
	float a_inv_10 = MdtiDifferenceOfProducts(p20.z, n.x, p20.x, n.z) * determinant_rcp;
	float a_inv_11 = MdtiDifferenceOfProducts(p10.x, n.z, p10.z, n.x) * determinant_rcp;
	float a_inv_20 = MdtiDifferenceOfProducts(p20.x, n.y, p20.y, n.x) * determinant_rcp;
	float a_inv_21 = MdtiDifferenceOfProducts(p10.y, n.x, p10.x, n.y) * determinant_rcp;
	
	for (u32 i = 0; i < attribute_count; i += 1) {
		float attribute_weight = attribute_weights[i];
		float s0 = a0[i] * attribute_weight;
		float s1 = a1[i] * attribute_weight;
		float s2 = a2[i] * attribute_weight;
		
		float s10 = s1 - s0;
		float s20 = s2 - s0;
		
		MdtVector3 g;
		g.x = a_inv_00 * s10 + a_inv_01 * s20;
		g.y = a_inv_10 * s10 + a_inv_11 * s20;
		g.z = a_inv_20 * s10 + a_inv_21 * s20;
		
		float d = s0 - MdtiDot(p0, g);
		
		//
		// A += g * g^T
		// b += d * g
		// c += d^2
		//
		quadric.a00 += (g.x * g.x) * weight;
		quadric.a11 += (g.y * g.y) * weight;
		quadric.a22 += (g.z * g.z) * weight;
		quadric.a01 += (g.x * g.y) * weight;
		quadric.a02 += (g.x * g.z) * weight;
		quadric.a12 += (g.y * g.z) * weight;
		
		quadric.b.x += (d * g.x) * weight;
		quadric.b.y += (d * g.y) * weight;
		quadric.b.z += (d * g.z) * weight;
		
		quadric.c += (d * d) * weight;
		
		quadric.attributes[i].g = g * weight;
		quadric.attributes[i].d = d * weight;
	}
}

static float MdtiComputeQuadricError(const MdtiQuadric& q, const MdtVector3& p) {
	//
	// error = p^T * A * p + 2 * b * v + c
	//
	//                   (a00, a01, a02)   (p.x)
	// (p.x, p.y, p.z) * (a01, a11, a12) * (p.y) + 2 * b * p + c
	//                   (a02, a12, a22)   (p.z)
	//
	float weighted_error = 
		p.x * (p.x * q.a00 + p.y * q.a01 + p.z * q.a02) +
		p.y * (p.x * q.a01 + p.y * q.a11 + p.z * q.a12) +
		p.z * (p.x * q.a02 + p.y * q.a12 + p.z * q.a22) +
		2.f * MdtiDot(q.b, p) +
		q.c;
	
	return weighted_error;
}

static float MdtiComputeQuadricErrorWithAttributes(const MdtiQuadricWithAttributes& q, const MdtVector3& p, u32 attribute_count) {
	//
	// error = p^T * A * p + 2 * b * v + c
	//
	//                           ( a00,   a01,   a02,  -g0.x, -gi.x)   (p.x)
	// (p.x, p.y, p.z, s0, si) * ( a01,   a11,   a12,  -g0.y, -gi.y) * (p.y) + 2 * (b, -d0, -di) * (p, s0, si) + (c + d0^2 + di^2)
	//                           ( a02,   a12,   a22,  -g0.z, -gi.z)   (p.z)
	//                           (-g0.x, -g0.y, -g0.z,  q.w,   0.0 )   (s0 )
	//                           (-gi.x, -gi.y, -gi.z,  0.0,   q.w )   (si )
	//
	float weighted_error = MdtiComputeQuadricError(q, p);
	
	if (q.weight < FLT_EPSILON) return weighted_error;
	
	float rcp_weight = 1.f / q.weight;
	for (u32 i = 0; i < attribute_count; i += 1) {
		auto g = q.attributes[i].g;
		auto d = q.attributes[i].d;
		
		float s = (MdtiDot(g, p) + d) * rcp_weight;
		
		//
		// Simplified by replacing first three lines with a dot product, and substituting -MdtiDot(g, p) for (d - s * q.weight).
		// Note that d0^2 + di^2 are added to c directly in MdtiComputeFaceQuadricWithAttributes.
		//
		// p.x * (-g.x * s) +
		// p.y * (-g.y * s) +
		// p.z * (-g.z * s) +
		// s * (-MdtiDot(g, p) + s * q.weight) +
		// -2.f * d * s;
		//
		float weighted_attribute_error = s * s * -q.weight;
		
		weighted_error += weighted_attribute_error;
	}
	
	return weighted_error;
}

// Attribute computation for zero weight quadrics should be handled by the caller.
static bool MdtiComputeWedgeAttributes(const MdtiQuadricWithAttributes& q, const MdtVector3& p, float* attributes, const float* rcp_attribute_weights, u32 attribute_count) {
	if (q.weight < FLT_EPSILON) return false;
	
	float rcp_weight = 1.f / q.weight;
	for (u32 i = 0; i < attribute_count; i += 1) {
		auto g = q.attributes[i].g;
		auto d = q.attributes[i].d;
		
		float s = (MdtiDot(g, p) + d) * rcp_weight;
		
		attributes[i] = s * rcp_attribute_weights[i];
	}
	
	return true;
}

static bool MdtiComputeOptimalVertexPosition(const MdtiQuadricWithAttributes& quadric, MdtVector3& optimal_position, u32 attribute_count) {
	//
	// For reference see [Hugues Hoppe 2000] Section 3 Quadric Metric Minimization.
	//
	// Note that definition of b = (d, d0, di) is negated in [Hugues Hoppe 2000] relative to [Hugues Hoppe 1999].
	// We're using definitions from [Hugues Hoppe 2000] where g*p + d = s.
	//
	
	if (quadric.weight < FLT_EPSILON) return false;
	
	// K = B * B^T
	float k00 = 0.f;
	float k11 = 0.f;
	float k22 = 0.f;
	float k01 = 0.f;
	float k02 = 0.f;
	float k12 = 0.f;
	
	// h = B * b2
	float h0 = 0.f;
	float h1 = 0.f;
	float h2 = 0.f;
	
	for (u32 i = 0; i < attribute_count; i += 1) {
		auto g = quadric.attributes[i].g;
		auto d = quadric.attributes[i].d;
		
		// B * B^T
		k00 += (g.x * g.x);
		k11 += (g.y * g.y);
		k22 += (g.z * g.z);
		k01 += (g.x * g.y);
		k02 += (g.x * g.z);
		k12 += (g.y * g.z);
		
		// B * b2
		h0 += (g.x * d);
		h1 += (g.y * d);
		h2 += (g.z * d);
	}
	
	// M = C - B * B^T * (1.0 / alpha)
	float rcp_weight = 1.f / quadric.weight;
	float m00 = quadric.a00 - k00 * rcp_weight;
	float m11 = quadric.a11 - k11 * rcp_weight;
	float m22 = quadric.a22 - k22 * rcp_weight;
	float m01 = quadric.a01 - k01 * rcp_weight;
	float m02 = quadric.a02 - k02 * rcp_weight;
	float m12 = quadric.a12 - k12 * rcp_weight;
	
	// Note that this expression is negated relative to [Hugues Hoppe 2000] because our b is using notation
	// from [Hugues Hoppe 1999] where it's negated. So both h and quadric.b are negated.
	float j0 = (h0 * rcp_weight - quadric.b.x);
	float j1 = (h1 * rcp_weight - quadric.b.y);
	float j2 = (h2 * rcp_weight - quadric.b.z);
	
	// Determinant of M.
	float det0 = m00 * MdtiDifferenceOfProducts(m11, m22, m12, m12);
	float det1 = m01 * MdtiDifferenceOfProducts(m01, m22, m12, m02);
	float det2 = m02 * MdtiDifferenceOfProducts(m01, m12, m11, m02);
	float determinant = det0 - det1 + det2;
	
	//
	// As an alternative to inverting M [HSUEH-TI DEREK LIU 2024] suggests Cholesky decomposition.
	// LU decomposition should work too. SVD could be used to find least squares solution.
	//
	if (fabsf(determinant) < FLT_EPSILON) return false;
	float determinant_rcp = 1.f / determinant;
	
	//
	// M inverse. Has to be computed with extra precision, otherwise vertex placement is all over the place.
	//
	float m_inv_00 = MdtiDifferenceOfProducts(m11, m22, m12, m12);
	float m_inv_01 = MdtiDifferenceOfProducts(m02, m12, m01, m22);
	float m_inv_02 = MdtiDifferenceOfProducts(m01, m12, m02, m11);
	float m_inv_11 = MdtiDifferenceOfProducts(m00, m22, m02, m02);
	float m_inv_12 = MdtiDifferenceOfProducts(m02, m01, m00, m12);
	float m_inv_22 = MdtiDifferenceOfProducts(m00, m11, m01, m01);
	
	optimal_position.x = (m_inv_00 * j0 + m_inv_01 * j1 + m_inv_02 * j2) * determinant_rcp;
	optimal_position.y = (m_inv_01 * j0 + m_inv_11 * j1 + m_inv_12 * j2) * determinant_rcp;
	optimal_position.z = (m_inv_02 * j0 + m_inv_12 * j1 + m_inv_22 * j2) * determinant_rcp;
	
	return true;
}


struct MdtiEdgeCollapseHeap {
	u16*   heap_index_to_edge_index = nullptr;
	u16*   edge_index_to_heap_index = nullptr;
	float* edge_collapse_errors     = nullptr;
	u32    count = 0;
};

static u32 HeapChildIndex0(u32 node_index) { return node_index * 2 + 1; }
static u32 HeapChildIndex1(u32 node_index) { return node_index * 2 + 2; }
static u32 HeapParentIndex(u32 node_index) { return (node_index - 1) / 2; }

static void EdgeCollapseHeapSwapElements(MdtiEdgeCollapseHeap& heap, u32 node_index_0, u32 node_index_1) {
	u16 node_0_edge_index = heap.heap_index_to_edge_index[node_index_0];
	u16 node_1_edge_index = heap.heap_index_to_edge_index[node_index_1];
	float node_0_error    = heap.edge_collapse_errors[node_index_0];
	float node_1_error    = heap.edge_collapse_errors[node_index_1];
	
	heap.heap_index_to_edge_index[node_index_0] = node_1_edge_index;
	heap.edge_collapse_errors[node_index_0]     = node_1_error;
	
	heap.heap_index_to_edge_index[node_index_1] = node_0_edge_index;
	heap.edge_collapse_errors[node_index_1]     = node_0_error;
	
	heap.edge_index_to_heap_index[node_1_edge_index] = (u16)node_index_0;
	heap.edge_index_to_heap_index[node_0_edge_index] = (u16)node_index_1;
}

static void EdgeCollapseHeapSiftDown(MdtiEdgeCollapseHeap& heap, u32 node_index) {
	u32 element_count = heap.count;
	while (HeapChildIndex0(node_index) < element_count) {
		u32 index_0 = HeapChildIndex0(node_index);
		u32 index_1 = HeapChildIndex1(node_index);
		
		u32 smallest_child_index = index_1 >= element_count ? index_0 : (heap.edge_collapse_errors[index_0] < heap.edge_collapse_errors[index_1] ? index_0 : index_1);
		
		if (heap.edge_collapse_errors[node_index] > heap.edge_collapse_errors[smallest_child_index]) {
			EdgeCollapseHeapSwapElements(heap, node_index, smallest_child_index);
		}
		
		node_index = smallest_child_index;
	}
}

static void MdtiEdgeCollapseHeapPop(MdtiEdgeCollapseHeap& heap) {
	MDT_ASSERT(heap.count != 0);
	
	heap.edge_collapse_errors[0]     = heap.edge_collapse_errors[heap.count - 1];
	heap.heap_index_to_edge_index[0] = heap.heap_index_to_edge_index[heap.count - 1];
	heap.count -= 1;
	
	heap.edge_index_to_heap_index[heap.heap_index_to_edge_index[0]] = 0;
	
	EdgeCollapseHeapSiftDown(heap, 0);
}

static void MdtiEdgeCollapseHeapUpdate(MdtiEdgeCollapseHeap& heap, float error) {
	MDT_ASSERT(error > heap.edge_collapse_errors[0]);
	heap.edge_collapse_errors[0] = error;
	EdgeCollapseHeapSiftDown(heap, 0);
}

static void MdtiEdgeCollapseHeapInitialize(MdtiEdgeCollapseHeap& heap) {
	MDT_PROFILER_SCOPE("MdtiEdgeCollapseHeapInitialize");
	if (heap.count <= 1) return;
	
	u32 node_index = HeapParentIndex(heap.count - 1);
	for (s32 i = (s32)node_index; i >= 0; i -= 1) {
		EdgeCollapseHeapSiftDown(heap, (u32)i);
	}
}


struct alignas(u32) MdtiDecimationMeshEdge {
	u16 position_index_0 = 0;
	u16 position_index_1 = 0;
};

struct MdtiDecimationMesh {
	// Vertex/Position data:
	MdtVector3 positions          [4096];
	u16 corner_vertex_index       [4096 * 3];
	u16 corner_position_index     [4096 * 3];
	u16 next_around_position      [4096 * 3];
	u16 prev_around_position      [4096 * 3];
	u16 position_corner_list_base [4096];
	
	// Edge data:
	u16 corner_edge_index         [4096 * 3];
	u16 next_around_edge          [4096 * 3];
	u16 prev_around_edge          [4096 * 3];
	u16 edge_corner_list_base     [4096 * 3];
	MdtiDecimationMeshEdge edges  [4096 * 3];
	
	// Source mappings:
	u32 source_mesh_vertex_indices  [4096];
	u32 source_mesh_position_indices[4096];
	u8  removed_face_mask           [4096];
	u8  updated_position_mask       [4096];
	u8  position_is_locked          [4096];
	
	// Transient state:
	u16 collapse_position_edge_index[4096];
	u8  vertex_wedge_index          [4096];
	
	MdtiQuadricWithAttributes quadrics_on_vertices [4096];
	MdtiQuadric               quadrics_on_positions[4096];
	
	MdtiQuadricWithAttributes wedge_quadrics[256];
	u16 wedge_vertex_index                  [256];
	u16 sparse_clear_vertex_index           [128];
	u32 sparse_clear_count;
	u32 wedge_count;
	
	float position_weight;
	float rcp_position_weight;
	
	float attribute_weights[MDT_MAX_ATTRIBUTE_STRIDE_DWORDS];
	float rcp_attribute_weights[MDT_MAX_ATTRIBUTE_STRIDE_DWORDS];
	
	u32 face_count;
	u32 edge_count;
	u32 vertex_count;
	u32 position_count;
	u32 attribute_count;
	
	MdtiEdgeCollapseHeap edge_collapse_heap;
};
static_assert(MDT_MAX_MESHLET_FACE_COUNT   * MDT_MESHLET_GROUP_SIZE <= 4096);
static_assert(MDT_MAX_MESHLET_VERTEX_COUNT * MDT_MESHLET_GROUP_SIZE <= 4096);

static MdtiVector3u MdtiComputeTriangleCornerIndices(u32 corner_index) {
	u32 triangle_index     = (corner_index * 43691u) >> 17u; // corner_index / 3u
	u32 base_corner_index  = triangle_index * 3;
	u32 local_corner_index = corner_index - base_corner_index;
	
	MdtiVector3u result; 
	result.x = corner_index + (s8)(0xFFFF02u >> (local_corner_index << 3)); // 0 -> +2, 1 -> -1, 2 -> -1
	result.y = corner_index;
	result.z = corner_index + (s8)(0xFE0101u >> (local_corner_index << 3)); // 0 -> +1, 1 -> +1, 2 -> -2
	
	return result;
}

static u32 MdtiEncodeEdge(u32 i0, u32 i1) {
	return i0 < i1 ? i0 | (i1 << 16) : i1 | (i0 << 16);
}

static void MdtiCornerListInsert(u16 element_index, u16 corner_index, u16* next, u16* prev, u16* base) {
	u16 corner_list_base = base[element_index];
	if (corner_list_base == u16_max) {
		base[element_index] = corner_index;
		prev[corner_index] = corner_index;
		next[corner_index] = corner_index;
	} else {
		next[prev[corner_list_base]] = corner_index;
		prev[corner_index] = prev[corner_list_base];
		next[corner_index] = corner_list_base;
		prev[corner_list_base] = corner_index;
	}
}

static void MdtiCornerListRemove(u16 element_index, u16 corner_index, u16* next, u16* prev, u16* base) {
	u16 prev_corner_index = prev[corner_index];
	u16 next_corner_index = next[corner_index];
	
	prev[next_corner_index] = prev_corner_index;
	next[prev_corner_index] = next_corner_index;
	
	// Remove the element if it lost it's last corner.
	base[element_index] = (prev_corner_index == corner_index) ? u16_max : prev_corner_index;
}

static void MdtiCornerListMerge(u16 base_index_0, u16 base_index_1, u16* MDTI_RESTRICT next, u16* MDTI_RESTRICT prev) {
	u16 base_index_0_prev = prev[base_index_0];
	u16 base_index_1_prev = prev[base_index_1];
	
	prev[base_index_0] = base_index_1_prev;
	next[base_index_1_prev] = base_index_0;
	
	prev[base_index_1] = base_index_0_prev;
	next[base_index_0_prev] = base_index_1;
}

template<typename Lambda>
static void MdtiIterateCornerList(u16* MDTI_RESTRICT next, u16 corner_list_base, Lambda&& lambda) {
	u16 current_corner_index = corner_list_base;
	do {
		lambda((u16)current_corner_index);
		current_corner_index = next[current_corner_index];
	} while (current_corner_index != corner_list_base);
}

template<typename Lambda>
static void MdtiIterateAdjacentEdgeCorners(u16 corner_list_base, Lambda&& lambda) {
	auto corner_indices = MdtiComputeTriangleCornerIndices(corner_list_base);
	lambda((u16)corner_indices.x); // Incoming edge.
	lambda((u16)corner_indices.y); // Outgoing edge.
}

struct MdtiCollapseResult {
	u32 removed_face_count = 0;
	u16 remaining_position_index = u16_max;
};

static void MdtiMergeEdges(MdtiDecimationMesh* MDTI_RESTRICT mesh, u16 marked_corner_index, u16 edge_corner_index) {
	u16 existing_edge  = mesh->collapse_position_edge_index[mesh->corner_position_index[marked_corner_index]];
	u16 candidate_edge = mesh->corner_edge_index[edge_corner_index];
	
	if (existing_edge != u16_max && existing_edge != candidate_edge) {
		MdtiIterateCornerList(mesh->next_around_edge, edge_corner_index, [&](u16 corner_index) {
			mesh->corner_edge_index[corner_index] = existing_edge;
		});
		
		MdtiCornerListMerge(mesh->edge_corner_list_base[existing_edge], edge_corner_index, mesh->next_around_edge, mesh->prev_around_edge);
		mesh->edge_corner_list_base[candidate_edge] = u16_max;
	}
}

static MdtiCollapseResult MdtiPerformEdgeCollapse(MdtiDecimationMesh* MDTI_RESTRICT mesh, u16 edge_index) {
	u32 removed_face_count = 0;
	
	MdtiIterateCornerList(mesh->next_around_edge, mesh->edge_corner_list_base[edge_index], [&](u16 corner_index) {
		auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
		
		MdtiCornerListRemove(mesh->corner_position_index[corner_indices.x], (u16)corner_indices.x, mesh->next_around_position, mesh->prev_around_position, mesh->position_corner_list_base);
		MdtiCornerListRemove(mesh->corner_position_index[corner_indices.y], (u16)corner_indices.y, mesh->next_around_position, mesh->prev_around_position, mesh->position_corner_list_base);
		MdtiCornerListRemove(mesh->corner_position_index[corner_indices.z], (u16)corner_indices.z, mesh->next_around_position, mesh->prev_around_position, mesh->position_corner_list_base);
		
		// The current edge is getting removed anyway, no point in updating it's linked list.
		// And it would require MdtiIterateCornerList to support removal while iterating, which is not needed anywhere else.
		MdtiCornerListRemove(mesh->corner_edge_index[corner_indices.x], (u16)corner_indices.x, mesh->next_around_edge, mesh->prev_around_edge, mesh->edge_corner_list_base);
		MdtiCornerListRemove(mesh->corner_edge_index[corner_indices.z], (u16)corner_indices.z, mesh->next_around_edge, mesh->prev_around_edge, mesh->edge_corner_list_base);
		
		mesh->removed_face_mask[corner_index / 3] = 1;
		removed_face_count += 1;
	});
	mesh->edge_corner_list_base[edge_index] = u16_max; // Manually mark the edge removed since we didn't update the corner list.
	
	auto edge = mesh->edges[edge_index];
	u16 base_index_0 = mesh->position_corner_list_base[edge.position_index_0];
	u16 base_index_1 = mesh->position_corner_list_base[edge.position_index_1];
	
	u16 remaining_position_index = u16_max;
	if (base_index_0 != u16_max && base_index_1 != u16_max) {
		// Mark incoming and outgoing edges at position_0 on the opposite corner positions.
		MdtiIterateCornerList(mesh->next_around_position, base_index_0, [&](u16 corner_index) {
			auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
			mesh->collapse_position_edge_index[mesh->corner_position_index[corner_indices.x]] = mesh->corner_edge_index[corner_indices.x]; // Edge X->Y, mark on vertex X.
			mesh->collapse_position_edge_index[mesh->corner_position_index[corner_indices.z]] = mesh->corner_edge_index[corner_indices.y]; // Edge Y->Z, mark on vertex Z.
		});
		
		MdtiIterateCornerList(mesh->next_around_position, base_index_1, [&](u16 corner_index) {
			mesh->corner_position_index[corner_index] = edge.position_index_0;
			
			// We've marked the ring 0 edges of position_0 on the corners X and Z,
			// now check if the position_1 has any duplicate edges and merge them.
			auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
			MdtiMergeEdges(mesh, (u16)corner_indices.x, (u16)corner_indices.x);
			MdtiMergeEdges(mesh, (u16)corner_indices.z, (u16)corner_indices.y);
			
			MdtiIterateAdjacentEdgeCorners(corner_index, [&](u16 corner_index) {
				auto& edge_0 = mesh->edges[mesh->corner_edge_index[corner_index]];
				edge_0.position_index_0 = edge_0.position_index_0 == edge.position_index_1 ? edge.position_index_0 : edge_0.position_index_0;
				edge_0.position_index_1 = edge_0.position_index_1 == edge.position_index_1 ? edge.position_index_0 : edge_0.position_index_1;
			});
		});
		
		// Clear the position to edge mapping.
		MdtiIterateCornerList(mesh->next_around_position, base_index_0, [&](u16 corner_index) {
			auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
			mesh->collapse_position_edge_index[mesh->corner_position_index[corner_indices.x]] = u16_max;
			mesh->collapse_position_edge_index[mesh->corner_position_index[corner_indices.z]] = u16_max;
		});
		
		MdtiCornerListMerge(base_index_0, base_index_1, mesh->next_around_position, mesh->prev_around_position);
		mesh->position_corner_list_base[edge.position_index_1] = u16_max;
		
		remaining_position_index = edge.position_index_0;
	} else if (base_index_0 != u16_max) {
		remaining_position_index = edge.position_index_0;
	} else if (base_index_1 != u16_max) {
		remaining_position_index = edge.position_index_1;
	}
	
	return { removed_face_count, remaining_position_index };
}



static void MdtiClearAttributeWedgeMap(MdtiDecimationMesh* MDTI_RESTRICT mesh) {
	u32 sparse_clear_count = mesh->sparse_clear_count;
	mesh->sparse_clear_count = 0;
	
	if (sparse_clear_count <= 128) {
		for (u32 i = 0; i < sparse_clear_count; i += 1) {
			mesh->vertex_wedge_index[mesh->sparse_clear_vertex_index[i]] = 0xFF;
		}
	} else {
		memset(mesh->vertex_wedge_index, 0xFF, mesh->vertex_count * sizeof(u8));
	}
}

constexpr static const u32 edge_collapse_candidate_position_count = 3;
constexpr static const u32 edge_collapse_candidate_position_mask  = (1u << edge_collapse_candidate_position_count) - 1;

static u32 MdtiValidateEdgeCollapsePositions(MdtiDecimationMesh* MDTI_RESTRICT mesh, MdtiDecimationMeshEdge edge, MdtVector3* candidate_positions) {
	u32 invalid_position_mask = 0;
	
	auto& vertex_0 = mesh->positions[edge.position_index_0];
	MdtiIterateCornerList(mesh->next_around_position, mesh->position_corner_list_base[edge.position_index_0], [&](u16 corner_index) {
		auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
		
		u16 i0 = mesh->corner_position_index[corner_indices.x];
		u16 i2 = mesh->corner_position_index[corner_indices.z];
		if (i0 == edge.position_index_1 || i2 == edge.position_index_1) return;
		
		auto& p0 = mesh->positions[i0];
		auto& p2 = mesh->positions[i2];
		
		auto p20 = p2 - p0;
		auto old_normal = MdtiCross(vertex_0 - p0, p20);
		
		invalid_position_mask |= MdtiDot(old_normal, MdtiCross(candidate_positions[1] - p0, p20)) <= 0.f ? (1u << 1) : 0u;
		invalid_position_mask |= MdtiDot(old_normal, MdtiCross(candidate_positions[2] - p0, p20)) <= 0.f ? (1u << 2) : 0u;
	});
	
	auto& vertex_1 = mesh->positions[edge.position_index_1];
	MdtiIterateCornerList(mesh->next_around_position, mesh->position_corner_list_base[edge.position_index_1], [&](u16 corner_index) {
		auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
		
		u16 i0 = mesh->corner_position_index[corner_indices.x];
		u16 i2 = mesh->corner_position_index[corner_indices.z];
		if (i0 == edge.position_index_0 || i2 == edge.position_index_0) return;
		
		auto& p0 = mesh->positions[i0];
		auto& p2 = mesh->positions[i2];
		
		auto p20 = p2 - p0;
		auto old_normal = MdtiCross(vertex_1 - p0, p20);
		
		invalid_position_mask |= MdtiDot(old_normal, MdtiCross(candidate_positions[0] - p0, p20)) <= 0.f ? (1u << 0) : 0u;
		invalid_position_mask |= MdtiDot(old_normal, MdtiCross(candidate_positions[2] - p0, p20)) <= 0.f ? (1u << 2) : 0u;
	});
	
	return edge_collapse_candidate_position_mask & ~invalid_position_mask;
}

struct MdtiEdgeCollapseError {
	float error = 0.f;
	MdtVector3 position;
};

static MdtiEdgeCollapseError MdtiComputeEdgeCollapseError(MdtiDecimationMesh* MDTI_RESTRICT mesh, u16 edge_index) {
	auto edge = mesh->edges[edge_index];
	
	constexpr static const u8  invalid_wedge_index  = 0xFF; // No wedge is assigned yet.
	constexpr static const u32 fallback_wedge_index = 0xFE; // Combine everything under a single wedge if we overflow 8 bits.
	
	u32 wedge_count        = 0;
	u32 sparse_clear_count = 0;
	MdtiIterateCornerList(mesh->next_around_edge, mesh->edge_corner_list_base[edge_index], [&](u16 corner_index) {
		auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
		
		u16 vertex_index_0 = mesh->corner_vertex_index[corner_indices.y]; // Current.
		u16 vertex_index_1 = mesh->corner_vertex_index[corner_indices.z]; // Next.
		
		u8 wedge_index_0 = mesh->vertex_wedge_index[vertex_index_0];
		u8 wedge_index_1 = mesh->vertex_wedge_index[vertex_index_1];
		
		if (wedge_index_0 == invalid_wedge_index && wedge_index_1 == invalid_wedge_index) {
			u32 wedge_index = wedge_count > fallback_wedge_index ? fallback_wedge_index : wedge_count++;
			mesh->vertex_wedge_index[vertex_index_0] = (u8)wedge_index;
			mesh->vertex_wedge_index[vertex_index_1] = (u8)wedge_index;
			
			mesh->sparse_clear_vertex_index[sparse_clear_count++ & 0x7F] = vertex_index_0;
			mesh->sparse_clear_vertex_index[sparse_clear_count++ & 0x7F] = vertex_index_1;
			
			mesh->wedge_vertex_index[wedge_index] = vertex_index_0;
			mesh->wedge_quadrics[wedge_index] = mesh->quadrics_on_vertices[vertex_index_0];
			
			MdtiAccumulateQuadricWithAttributes(mesh->wedge_quadrics[wedge_index], mesh->quadrics_on_vertices[vertex_index_1], mesh->attribute_count);
		} else if (wedge_index_0 == invalid_wedge_index && wedge_index_1 != invalid_wedge_index) {
			mesh->vertex_wedge_index[vertex_index_0] = (u8)wedge_index_1;
			mesh->sparse_clear_vertex_index[sparse_clear_count++ & 0x7F] = vertex_index_0;
			
			MdtiAccumulateQuadricWithAttributes(mesh->wedge_quadrics[wedge_index_1], mesh->quadrics_on_vertices[vertex_index_0], mesh->attribute_count);
		} else if (wedge_index_0 != invalid_wedge_index && wedge_index_1 == invalid_wedge_index) {
			mesh->vertex_wedge_index[vertex_index_1] = (u8)wedge_index_0;
			mesh->sparse_clear_vertex_index[sparse_clear_count++ & 0x7F] = vertex_index_1;
			
			MdtiAccumulateQuadricWithAttributes(mesh->wedge_quadrics[wedge_index_0], mesh->quadrics_on_vertices[vertex_index_1], mesh->attribute_count);
		}
	});
	
	auto accumulate_quadrics = [&](u16 corner_index) {
		u16 vertex_index = mesh->corner_vertex_index[corner_index];
		
		if (mesh->vertex_wedge_index[vertex_index] == invalid_wedge_index) {
			u32 wedge_index = wedge_count > fallback_wedge_index ? fallback_wedge_index : wedge_count++;
			mesh->vertex_wedge_index[vertex_index] = (u8)wedge_index;
			mesh->sparse_clear_vertex_index[sparse_clear_count++ & 0x7F] = vertex_index;
			
			mesh->wedge_vertex_index[wedge_index] = vertex_index;
			mesh->wedge_quadrics[wedge_index] = mesh->quadrics_on_vertices[vertex_index];
		}
	};
	
	MdtiIterateCornerList(mesh->next_around_position, mesh->position_corner_list_base[edge.position_index_0], accumulate_quadrics);
	MdtiIterateCornerList(mesh->next_around_position, mesh->position_corner_list_base[edge.position_index_1], accumulate_quadrics);
	
	auto edge_quadrics = mesh->quadrics_on_positions[edge.position_index_0];
	MdtiAccumulateQuadric(edge_quadrics, mesh->quadrics_on_positions[edge.position_index_1]);
	
	
	// Try a few different positions for the new vertex.
	MdtVector3 candidate_positions[edge_collapse_candidate_position_count];
	candidate_positions[0] = mesh->positions[edge.position_index_0];
	candidate_positions[1] = mesh->positions[edge.position_index_1];
	candidate_positions[2] = (candidate_positions[0] * 0.5f) + (candidate_positions[1] * 0.5f);
	
	auto total_quadric = mesh->wedge_quadrics[0];
	for (u32 wedge_index = 1; wedge_index < wedge_count; wedge_index += 1) {
		MdtiAccumulateQuadricWithAttributes(total_quadric, mesh->wedge_quadrics[wedge_index], mesh->attribute_count);
	}
	MdtiAccumulateQuadric(total_quadric, edge_quadrics);
	
	MdtVector3 optimal_position;
	if (MdtiComputeOptimalVertexPosition(total_quadric, optimal_position, mesh->attribute_count)) {
		// Override average position with optimal position if it can be computed.
		candidate_positions[2] = optimal_position * mesh->rcp_position_weight;
	}
	u32 valid_position_mask = MdtiValidateEdgeCollapsePositions(mesh, edge, candidate_positions);
	
	
	MdtiEdgeCollapseError result;
	result.error = FLT_MAX;
	
	float position_weight = mesh->position_weight;
	for (u32 i = 0; i < edge_collapse_candidate_position_count; i += 1) {
		float error = MdtiComputeQuadricError(edge_quadrics, candidate_positions[i] * position_weight);
		
		for (u32 wedge_index = 0; wedge_index < wedge_count; wedge_index += 1) {
			error += MdtiComputeQuadricErrorWithAttributes(mesh->wedge_quadrics[wedge_index], candidate_positions[i] * position_weight, mesh->attribute_count);
		}
		error = fabsf(error);
		
		if ((valid_position_mask & (1u << i)) == 0) {
			error += total_quadric.weight;
		}
		
		if (result.error > error) {
			result.error = error;
			result.position = candidate_positions[i];
		}
	}
	
	mesh->sparse_clear_count = sparse_clear_count;
	mesh->wedge_count        = wedge_count;
	
	return result;
}


static float MdtiDecimateMesh(MdtiDecimationMesh* MDTI_RESTRICT mesh) {
	MDT_PROFILER_SCOPE("MdtiDecimateMesh");
	
	float max_error = 0.f;
	
	s32 faces_to_remove = (s32)(mesh->face_count / 2u);
	while (faces_to_remove > 0 && mesh->edge_collapse_heap.count != 0) {
		u16 edge_index = mesh->edge_collapse_heap.heap_index_to_edge_index[0];
		
		if (mesh->edge_corner_list_base[edge_index] == u16_max) {
			MdtiEdgeCollapseHeapPop(mesh->edge_collapse_heap);
			continue;
		}
		
		auto collapse_error = MdtiComputeEdgeCollapseError(mesh, edge_index);
		if (collapse_error.error > mesh->edge_collapse_heap.edge_collapse_errors[0] * 4.f) {
			MdtiEdgeCollapseHeapUpdate(mesh->edge_collapse_heap, collapse_error.error);
			MdtiClearAttributeWedgeMap(mesh);
			continue;
		}
		
		MdtiEdgeCollapseHeapPop(mesh->edge_collapse_heap);
		max_error = MdtiMax(max_error, collapse_error.error);
		
		
		auto collapse_result = MdtiPerformEdgeCollapse(mesh, edge_index);
		faces_to_remove -= collapse_result.removed_face_count;
		
		if (collapse_result.remaining_position_index != u16_max) {
			auto edge = mesh->edges[edge_index];
			
			auto quadric = mesh->quadrics_on_positions[edge.position_index_0];
			MdtiAccumulateQuadric(quadric, mesh->quadrics_on_positions[edge.position_index_1]);
			
			mesh->quadrics_on_positions[collapse_result.remaining_position_index] = quadric;
			mesh->updated_position_mask[collapse_result.remaining_position_index] = 1;
			mesh->positions[collapse_result.remaining_position_index] = collapse_error.position;
			
			for (u32 i = 0; i < mesh->wedge_count; i += 1) {
				auto& wedge_quadric = mesh->wedge_quadrics[i];
				u16   vertex_index  = mesh->wedge_vertex_index[i];
				
				mesh->quadrics_on_vertices[vertex_index] = wedge_quadric;
			}
			
			u16 corner_list_base = mesh->position_corner_list_base[collapse_result.remaining_position_index];
			MdtiIterateCornerList(mesh->next_around_position, corner_list_base, [&](u16 corner_index) {
				u8 wedge_index = mesh->vertex_wedge_index[mesh->corner_vertex_index[corner_index]];
				mesh->corner_vertex_index[corner_index] = mesh->wedge_vertex_index[wedge_index];
			});
			
			MdtiClearAttributeWedgeMap(mesh);
		}
	}
	
	return sqrtf(max_error) * mesh->rcp_position_weight;
}

static MdtiIndexHashTable MdtiCreateIndexHashTable(MdtAllocatorCallbacks* alloc, u32 capacity) {
	MdtiIndexHashTable table;
	table.capacity = MdtiRoundUpToPowerOfTwo(capacity * 100u / 75u);
	table.data   = MdtiAllocate<u16>(alloc, table.capacity);
	table.count  = 0;
	return table;
}

static u16 MdtiHashTableAddIndex(MdtiIndexHashTable& table, u32* values, u32 value) {
	u32 mask = table.capacity - 1;
	u32 hash = MdtiWyHash32x2(value, 0);
	
	for (u32 psl = 0, index = hash & mask; psl <= mask; psl += 1, index = (index + psl) & mask) {
		u16 existing_index = table.data[index];
		if (existing_index == u16_max) {
			u16 result_index = (u16)(table.count++);
			values[result_index] = value;
			table.data[index] = result_index;
			return result_index;
		}
		
		if (values[existing_index] == value) {
			return existing_index;
		}
	}
	
	return u16_max;
}

struct MdtiDecimationMeshBuildContext {
	MdtiIndexHashTable vertex_index_hash_table;
	MdtiIndexHashTable position_index_hash_table;
	MdtiIndexHashTable edge_hash_table;
};

static void MdtiBuildDecimationMesh(const MdtiMesh& mesh, MdtiDecimationMesh& MDTI_RESTRICT dmesh, MdtiDecimationMeshBuildContext context, u32* is_position_locked, u32 begin_triangle_index, u32 end_triangle_index) {
	MDT_PROFILER_SCOPE("MdtiBuildDecimationMesh");
	
	memset(context.vertex_index_hash_table.data,   0xFF, context.vertex_index_hash_table.capacity   * sizeof(u16));
	memset(context.position_index_hash_table.data, 0xFF, context.position_index_hash_table.capacity * sizeof(u16));
	memset(context.edge_hash_table.data,           0xFF, context.edge_hash_table.capacity           * sizeof(u16));
	
	for (u32 i = begin_triangle_index * 3; i < end_triangle_index * 3; i += 1) {
		u32 vertex_index   = mesh.indices[i];
		u32 position_index = mesh.vertex_to_position_index[vertex_index];
		
		u16 dmesh_vertex_index   = MdtiHashTableAddIndex(context.vertex_index_hash_table,   dmesh.source_mesh_vertex_indices,   vertex_index);
		u16 dmesh_position_index = MdtiHashTableAddIndex(context.position_index_hash_table, dmesh.source_mesh_position_indices, position_index);
		
		u32 corner_index = i - begin_triangle_index * 3;
		dmesh.corner_position_index[corner_index] = dmesh_position_index;
		dmesh.corner_vertex_index[corner_index]   = dmesh_vertex_index;
	}
	
	dmesh.face_count      = end_triangle_index - begin_triangle_index;
	dmesh.vertex_count    = context.vertex_index_hash_table.count;
	dmesh.position_count  = context.position_index_hash_table.count;
	dmesh.attribute_count = (mesh.vertex_stride_bytes - sizeof(MdtVector3)) / sizeof(float);
	
	
	for (u32 dmesh_position_index = 0; dmesh_position_index < dmesh.position_count; dmesh_position_index += 1) {
		u32 position_index = dmesh.source_mesh_position_indices[dmesh_position_index];
		
		dmesh.position_is_locked[dmesh_position_index] = is_position_locked[position_index] == (u32_max - 1) ? 1 : 0;
		dmesh.positions[dmesh_position_index] = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, position_index);
	}
	
	memset(dmesh.position_corner_list_base,    0xFF, dmesh.vertex_count   * sizeof(u16));
	memset(dmesh.edge_corner_list_base,        0xFF, dmesh.face_count * 3 * sizeof(u16));
	memset(dmesh.collapse_position_edge_index, 0xFF, dmesh.vertex_count   * sizeof(u16));
	memset(dmesh.removed_face_mask,               0, dmesh.face_count     * sizeof(u8));
	memset(dmesh.updated_position_mask,           0, dmesh.vertex_count   * sizeof(u8));
	memset(dmesh.vertex_wedge_index,           0xFF, dmesh.vertex_count   * sizeof(u8));
	
	for (u32 i = 0; i < dmesh.face_count * 3; i += 3) {
		u16 i0 = dmesh.corner_position_index[i + 0];
		u16 i1 = dmesh.corner_position_index[i + 1];
		u16 i2 = dmesh.corner_position_index[i + 2];
		MDT_ASSERT(i0 != i1 && i1 != i2 && i2 != i0);
		
		u16 e0 = MdtiHashTableAddIndex(context.edge_hash_table, (u32*)dmesh.edges, MdtiEncodeEdge(i0, i1));
		u16 e1 = MdtiHashTableAddIndex(context.edge_hash_table, (u32*)dmesh.edges, MdtiEncodeEdge(i1, i2));
		u16 e2 = MdtiHashTableAddIndex(context.edge_hash_table, (u32*)dmesh.edges, MdtiEncodeEdge(i2, i0));
		static_assert(sizeof(MdtiDecimationMeshEdge) == sizeof(u32));
		
		dmesh.corner_edge_index[i + 0] = e0;
		dmesh.corner_edge_index[i + 1] = e1;
		dmesh.corner_edge_index[i + 2] = e2;
		
		MdtiCornerListInsert(i0, (u16)(i + 0), dmesh.next_around_position, dmesh.prev_around_position, dmesh.position_corner_list_base);
		MdtiCornerListInsert(i1, (u16)(i + 1), dmesh.next_around_position, dmesh.prev_around_position, dmesh.position_corner_list_base);
		MdtiCornerListInsert(i2, (u16)(i + 2), dmesh.next_around_position, dmesh.prev_around_position, dmesh.position_corner_list_base);
		
		MdtiCornerListInsert(e0, (u16)(i + 0), dmesh.next_around_edge, dmesh.prev_around_edge, dmesh.edge_corner_list_base);
		MdtiCornerListInsert(e1, (u16)(i + 1), dmesh.next_around_edge, dmesh.prev_around_edge, dmesh.edge_corner_list_base);
		MdtiCornerListInsert(e2, (u16)(i + 2), dmesh.next_around_edge, dmesh.prev_around_edge, dmesh.edge_corner_list_base);
	}
	dmesh.edge_count = context.edge_hash_table.count;
	
	memset(dmesh.quadrics_on_vertices,  0, dmesh.vertex_count * sizeof(MdtiQuadricWithAttributes));
	memset(dmesh.quadrics_on_positions, 0, dmesh.vertex_count * sizeof(MdtiQuadric));
	
	
	for (u32 i = 0; i < MDT_MAX_ATTRIBUTE_STRIDE_DWORDS; i += 1) {
		float attribute_weight = mesh.attribute_weights && i < dmesh.attribute_count ? mesh.attribute_weights[i] : 1.f;
		
		dmesh.attribute_weights[i]     = attribute_weight;
		dmesh.rcp_attribute_weights[i] = 1.f / attribute_weight;
	}
	
	{
		MDT_PROFILER_SCOPE("ComputePositionWeight");
		
		float twice_mesh_surface_area = 0.f;
		for (u32 i = 0; i < dmesh.face_count * 3; i += 3) {
			auto& p0 = dmesh.positions[dmesh.corner_position_index[i + 0]];
			auto& p1 = dmesh.positions[dmesh.corner_position_index[i + 1]];
			auto& p2 = dmesh.positions[dmesh.corner_position_index[i + 2]];
			
			twice_mesh_surface_area += MdtiLength(MdtiCross(p1 - p0, p2 - p0));
		}
		
		//
		// Scale the mesh such that average face surface area is equal to geometric_weight^2.
		// See [Karis 2021] for reference.
		//
		float face_surface_area       = dmesh.face_count != 0 ? (twice_mesh_surface_area * 0.5f) / (float)dmesh.face_count : 1.f;
		float rcp_target_face_size    = 1.f / mesh.geometric_weight;
		float rcp_mesh_position_scale = sqrtf(face_surface_area) * rcp_target_face_size;
		float mesh_position_scale     = 1.f / rcp_mesh_position_scale;
		
		bool is_valid_position_scale = (rcp_mesh_position_scale > FLT_EPSILON);
		dmesh.position_weight     = is_valid_position_scale ? mesh_position_scale     : 1.f;
		dmesh.rcp_position_weight = is_valid_position_scale ? rcp_mesh_position_scale : 1.f;
	}
	
	{
		MDT_PROFILER_SCOPE("BuildFaceQuadrics");
		
		float position_weight = dmesh.position_weight;
		for (u32 i = 0; i < dmesh.face_count * 3; i += 3) {
			u32 i0 = dmesh.corner_vertex_index[i + 0];
			u32 i1 = dmesh.corner_vertex_index[i + 1];
			u32 i2 = dmesh.corner_vertex_index[i + 2];
			
			auto& v0 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, dmesh.source_mesh_vertex_indices[i0]);
			auto& v1 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, dmesh.source_mesh_vertex_indices[i1]);
			auto& v2 = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, dmesh.source_mesh_vertex_indices[i2]);
			
			MdtiQuadricWithAttributes quadric;
			MdtiComputeFaceQuadricWithAttributes(quadric, v0 * position_weight, v1 * position_weight, v2 * position_weight, &v0.x + 3, &v1.x + 3, &v2.x + 3, dmesh.attribute_weights, dmesh.attribute_count);
			
			MdtiAccumulateQuadricWithAttributes(dmesh.quadrics_on_vertices[i0], quadric, dmesh.attribute_count);
			MdtiAccumulateQuadricWithAttributes(dmesh.quadrics_on_vertices[i1], quadric, dmesh.attribute_count);
			MdtiAccumulateQuadricWithAttributes(dmesh.quadrics_on_vertices[i2], quadric, dmesh.attribute_count);
		}
	}
	
	{
		MDT_PROFILER_SCOPE("BuildEdgeQuardics");
		
		float position_weight = dmesh.position_weight;
		for (u32 edge_index = 0; edge_index < dmesh.edge_count; edge_index += 1) {
			auto corner_indices = MdtiComputeTriangleCornerIndices(dmesh.edge_corner_list_base[edge_index]);
			
			u16 vertex_index_0 = dmesh.corner_vertex_index[corner_indices.y]; // Current.
			u16 vertex_index_1 = dmesh.corner_vertex_index[corner_indices.z]; // Next.
			
			u32 edge_degree = 0;
			bool attribute_edge = false;
			MdtiIterateCornerList(dmesh.next_around_edge, (u16)corner_indices.y, [&](u16 corner_index) {
				u16 vertex_index = dmesh.corner_vertex_index[corner_index];
				attribute_edge |= (vertex_index != vertex_index_0) && (vertex_index != vertex_index_1);
				edge_degree += 1;
			});
			
			if (edge_degree == 1 || attribute_edge) {
				auto edge = dmesh.edges[edge_index];
				
				float quadric_weight = (default_edge_quadric_weight / (float)edge_degree);
				MdtiIterateCornerList(dmesh.next_around_edge, (u16)corner_indices.y, [&](u16 corner_index) {
					auto corner_indices = MdtiComputeTriangleCornerIndices(corner_index);
					auto& p0 = dmesh.positions[dmesh.corner_position_index[corner_indices.y]];
					auto& p1 = dmesh.positions[dmesh.corner_position_index[corner_indices.z]];
					auto& p2 = dmesh.positions[dmesh.corner_position_index[corner_indices.x]];
					
					MdtiQuadric quadric;
					MdtiComputeEdgeQuadric(quadric, p0 * position_weight, p1 * position_weight, p2 * position_weight, quadric_weight);
					
					MdtiAccumulateQuadric(dmesh.quadrics_on_positions[edge.position_index_0], quadric);
					MdtiAccumulateQuadric(dmesh.quadrics_on_positions[edge.position_index_1], quadric);
				});
			}
		}
	}
	
	{
		MDT_PROFILER_SCOPE("BuildEdgeCollapseHeap");
		
		u32 heap_index = 0;
		for (u32 edge_index = 0; edge_index < dmesh.edge_count; edge_index += 1) {
			auto edge = dmesh.edges[edge_index];
			if (dmesh.position_is_locked[edge.position_index_0] == 0 && dmesh.position_is_locked[edge.position_index_1] == 0) {
				auto collapse_error = MdtiComputeEdgeCollapseError(&dmesh, (u16)edge_index);
				dmesh.edge_collapse_heap.edge_collapse_errors[heap_index]     = collapse_error.error;
				dmesh.edge_collapse_heap.edge_index_to_heap_index[edge_index] = (u16)heap_index;
				dmesh.edge_collapse_heap.heap_index_to_edge_index[heap_index] = (u16)edge_index;
				MdtiClearAttributeWedgeMap(&dmesh);
				
				heap_index += 1;
			}
		}
		dmesh.edge_collapse_heap.count = heap_index;
		
		MdtiEdgeCollapseHeapInitialize(dmesh.edge_collapse_heap);
	}
}

static void MdtiCommitMeshEdits(MdtiMesh& mesh, MdtiDecimationMesh& MDTI_RESTRICT dmesh, u8* updated_vertex_mask, u32 begin_triangle_index) {
	MDT_PROFILER_SCOPE("MdtiCommitMeshEdits");
	
	for (u32 dmesh_position_index = 0; dmesh_position_index < dmesh.position_count; dmesh_position_index += 1) {
		u16 corner_list_base = dmesh.position_corner_list_base[dmesh_position_index];
		if (dmesh.updated_position_mask[dmesh_position_index] == 0 || corner_list_base == u16_max) continue;
		MDT_ASSERT(dmesh.position_is_locked[dmesh_position_index] == 0);
		
		u32 position_index = dmesh.source_mesh_vertex_indices[dmesh.corner_vertex_index[corner_list_base]];
		MdtiIterateCornerList(dmesh.next_around_position, corner_list_base, [&](u16 corner_index) {
			u32 dmesh_vertex_index = dmesh.corner_vertex_index[corner_index];
			u32 vertex_index = dmesh.source_mesh_vertex_indices[dmesh_vertex_index];
			
			auto& vertex = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, vertex_index);
			vertex = dmesh.positions[dmesh_position_index];
			
			if (MdtiComputeWedgeAttributes(dmesh.quadrics_on_vertices[dmesh_vertex_index], vertex * dmesh.position_weight, &vertex.x + 3, dmesh.rcp_attribute_weights, dmesh.attribute_count) && mesh.normalize_vertex_attributes) {
				mesh.normalize_vertex_attributes(&vertex.x + 3); // TODO: Pass in the whole vertex.
			}
			
			mesh.vertex_to_position_index[vertex_index] = position_index;
			updated_vertex_mask[vertex_index] = 1;
		});
	}
	
	for (u32 dmesh_triangle_index = 0; dmesh_triangle_index < dmesh.face_count; dmesh_triangle_index += 1) {
		u32 source_triangle_index = dmesh_triangle_index + begin_triangle_index;
		
		if (dmesh.removed_face_mask[dmesh_triangle_index]) {
			mesh.indices[source_triangle_index * 3 + 0] = u32_max;
			mesh.indices[source_triangle_index * 3 + 1] = u32_max;
			mesh.indices[source_triangle_index * 3 + 2] = u32_max;
		} else {
			mesh.indices[source_triangle_index * 3 + 0] = dmesh.source_mesh_vertex_indices[dmesh.corner_vertex_index[dmesh_triangle_index * 3 + 0]];
			mesh.indices[source_triangle_index * 3 + 1] = dmesh.source_mesh_vertex_indices[dmesh.corner_vertex_index[dmesh_triangle_index * 3 + 1]];
			mesh.indices[source_triangle_index * 3 + 2] = dmesh.source_mesh_vertex_indices[dmesh.corner_vertex_index[dmesh_triangle_index * 3 + 2]];
		}
	}
}

static void MdtiDecimateMeshletGroups(MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, const MdtiClodBuildContext& context, u8* updated_vertex_mask) {
	MDT_PROFILER_SCOPE("MdtiDecimateMeshletGroups");
	
	u32* is_position_locked = MdtiAllocateMemset<u32>(alloc, mesh.vertex_count, 0xFF);
	for (u32 meshlet_group_index = 0, begin_triangle_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = context.meshlet_group_triangle_prefix_sum[meshlet_group_index];
		
		for (u32 i = begin_triangle_index * 3; i < end_triangle_index * 3; i += 1) {
			u32 position_index = mesh.vertex_to_position_index[mesh.indices[i]];
			
			u32 previous_group_index = is_position_locked[position_index];
			if (previous_group_index == u32_max) {
				is_position_locked[position_index] = meshlet_group_index;
			} else if (previous_group_index != meshlet_group_index) {
				is_position_locked[position_index] = u32_max - 1;
			}
		}
		
		begin_triangle_index = end_triangle_index;
	}
	
	MdtiDecimationMeshBuildContext build_context;
	build_context.vertex_index_hash_table   = MdtiCreateIndexHashTable(alloc, 4096);
	build_context.position_index_hash_table = MdtiCreateIndexHashTable(alloc, 4096);
	build_context.edge_hash_table           = MdtiCreateIndexHashTable(alloc, 4096 * 3);
	
	auto* dmesh = MdtiAllocate<MdtiDecimationMesh>(alloc, 1);
	dmesh->edge_collapse_heap.edge_collapse_errors     = MdtiAllocate<float>(alloc, 4096 * 3);
	dmesh->edge_collapse_heap.edge_index_to_heap_index = MdtiAllocate<u16>(alloc, 4096 * 3);
	dmesh->edge_collapse_heap.heap_index_to_edge_index = MdtiAllocate<u16>(alloc, 4096 * 3);
	
	for (u32 meshlet_group_index = 0, begin_triangle_index = 0; meshlet_group_index < context.meshlet_group_count; meshlet_group_index += 1) {
		u32 end_triangle_index = context.meshlet_group_triangle_prefix_sum[meshlet_group_index];
		
		MdtiBuildDecimationMesh(mesh, *dmesh, build_context, is_position_locked, begin_triangle_index, end_triangle_index);
		float decimation_error = MdtiDecimateMesh(dmesh);
		MdtiCommitMeshEdits(mesh, *dmesh, updated_vertex_mask, begin_triangle_index);
		
		auto& meshlet_group = context.meshlet_groups[meshlet_group_index];
		meshlet_group.error_metric.error = MdtiMax(meshlet_group.error_metric.error, decimation_error);
		
		begin_triangle_index = end_triangle_index;
	}
	MdtiDeallocate(alloc, dmesh->edge_collapse_heap.heap_index_to_edge_index);
	MdtiDeallocate(alloc, dmesh->edge_collapse_heap.edge_index_to_heap_index);
	MdtiDeallocate(alloc, dmesh->edge_collapse_heap.edge_collapse_errors);
	MdtiDeallocate(alloc, build_context.vertex_index_hash_table.data);
	MdtiDeallocate(alloc, build_context.position_index_hash_table.data);
	MdtiDeallocate(alloc, build_context.edge_hash_table.data);
	MdtiDeallocate(alloc, dmesh);
	MdtiDeallocate(alloc, is_position_locked);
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
static void MdtiReserveOutputArray(MdtAllocatorCallbacks* alloc, T*& memory_block, u32 new_count, u32& capacity, u32 element_size = sizeof(T)) {
	if (new_count > capacity) {
		capacity = new_count * 3 / 2;
		memory_block = MdtiReallocate<T>(alloc, memory_block, capacity, element_size);
	}
}

static void MdtiAppendVertices(MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, MdtContinuousLodBuildResult& build_result, u8* updated_vertex_mask, u32* vertex_to_output_vertex_index, u32& reserved_vertex_count) {
	MDT_PROFILER_SCOPE("MdtiAppendVertices");
	
	u32 new_vertex_count = 0;
	for (u32 vertex_index = 0; vertex_index < mesh.vertex_count; vertex_index += 1) {
		new_vertex_count += updated_vertex_mask[vertex_index];
	}
	
	MdtiReserveOutputArray(alloc, build_result.vertices, build_result.vertex_count + new_vertex_count, reserved_vertex_count, mesh.vertex_stride_bytes);
	
	for (u32 vertex_index = 0; vertex_index < mesh.vertex_count; vertex_index += 1) {
		if (updated_vertex_mask[vertex_index] == 0) continue;
		updated_vertex_mask[vertex_index] = 0;
		
		u32 output_vertex_index = build_result.vertex_count++;
		vertex_to_output_vertex_index[vertex_index] = output_vertex_index;
		
		memcpy((u8*)build_result.vertices + mesh.vertex_stride_bytes * output_vertex_index, (u8*)mesh.vertices + mesh.vertex_stride_bytes * vertex_index, mesh.vertex_stride_bytes);
	}
}

template<typename T>
static void MdtiWriteMeshletOutputArray(T* output_array, T* source_array, u32& output_offset, u32& output_begin_index, u32& output_end_index, u32 begin_index, u32 end_index) {
	u32 count = end_index - begin_index;
	
	output_begin_index = output_offset;
	output_end_index   = output_offset + count;
	
	memcpy(output_array + output_offset, source_array + begin_index, count * sizeof(T));
	output_offset += count;
}

static void MdtiAppendMeshletVertexIndicesAndTriangles(MdtAllocatorCallbacks* alloc, MdtiClodBuildContext& context, MdtContinuousLodBuildResult& build_result, u32* vertex_to_output_vertex_index, u32& reserved_meshlet_vertex_index_count, u32& reserved_meshlet_triangle_count) {
	MDT_PROFILER_SCOPE("MdtiAppendMeshletVertexIndicesAndTriangles");
	
	MdtiReserveOutputArray(alloc, build_result.meshlet_vertex_indices, build_result.meshlet_vertex_index_count + context.meshlet_vertex_index_count, reserved_meshlet_vertex_index_count);
	MdtiReserveOutputArray(alloc, build_result.meshlet_triangles,      build_result.meshlet_triangle_count     + context.meshlet_triangle_count,     reserved_meshlet_triangle_count);
	
	for (u32 i = 0; i < context.meshlet_vertex_index_count; i += 1) {
		context.meshlet_vertex_indices[i] = vertex_to_output_vertex_index[context.meshlet_vertex_indices[i]];
	}
	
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
	u32 reserved_vertex_count               = 0;
	
	u8*  updated_vertex_mask           = MdtiAllocateMemset<u8>(&alloc, mesh.vertex_count, 1);
	u32* vertex_to_output_vertex_index = MdtiAllocate<u32>(&alloc, mesh.vertex_count);
	MdtiAppendVertices(mesh, &alloc, build_result, updated_vertex_mask, vertex_to_output_vertex_index, reserved_vertex_count);
	
	MdtiPreviousClodLevel previous_level = {};
	previous_level.meshlet_group_count = 1;
	
	for (u32 level_of_detail_index = 0; level_of_detail_index < MDT_MAX_CLOD_LEVEL_COUNT; level_of_detail_index += 1) {
		auto& level = build_result.levels[build_result.level_count++];
		level.begin_meshlet_groups_index = build_result.meshlet_group_count;
		level.begin_meshlets_index       = build_result.meshlet_count;
		
		MdtiClodBuildContext context = {};
		MdtiBuildMeshlets(mesh, &alloc, previous_level, inputs->meshlet_target_triangle_count, inputs->meshlet_target_vertex_count, context);
		MdtiBuildMeshletGroups(mesh, &alloc, context);
		MdtiAppendMeshletVertexIndicesAndTriangles(&alloc, context, build_result, vertex_to_output_vertex_index, reserved_meshlet_vertex_index_count, reserved_meshlet_triangle_count);
		MdtiSortTrianglesByMeshletGroup(mesh, &alloc, context);
		bool is_last_level_of_detail = MdtiIsLastLevelOfDetail(mesh, inputs, context, previous_level, level_of_detail_index);
		if (is_last_level_of_detail == false) {
			MdtiDecimateMeshletGroups(mesh, &alloc, context, updated_vertex_mask);
			MdtiAppendVertices(mesh, &alloc, build_result, updated_vertex_mask, vertex_to_output_vertex_index, reserved_vertex_count);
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
	MdtiDeallocate(&alloc, updated_vertex_mask);
	MdtiDeallocate(&alloc, vertex_to_output_vertex_index);
	MdtiDeallocate(&alloc, mesh.vertices);
	MdtiDeallocate(&alloc, mesh.indices);
	MdtiDeallocate(&alloc, mesh.vertex_to_position_index);
	
	*result = build_result;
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
