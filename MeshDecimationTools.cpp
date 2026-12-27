#include "MeshDecimationTools.h"

#include <string.h>
#include <stdlib.h>
#include <float.h>

//
// References:
// - Michael Herf. 2001. Radix Tricks. https://stereopsis.com/radix.html
// - P. Ganestam, R. Barringer, M. Doggett, and T. Akenine-Möller. 2015. Bonsai: Rapid Bounding Volume Hierarchy Generation using Mini Trees.
// - JACOB HAYDEL, ANDREW KENSLER, ERIK BRUNVAND, CEM YUKSEL. 2026. Memory-Efficient Bounding Volume Hierarchies with Merged Nodes for Hardware Ray Tracing.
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


struct MdtiAabb3 {
	MdtVector3 min;
	MdtVector3 max;
};

struct MdtiVector3u {
	u32 x = 0;
	u32 y = 0;
	u32 z = 0;
};

static u32 MdtiDivideAndRoundUp(u32 numerator, u32 denominator) {
	return (numerator + denominator - 1) / denominator;
}

static u32 MdtiMax(u32 lh, u32 rh) {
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
	u32    vertex_count        = 0;
	u32    index_count         = 0;
	u32    vertex_stride_bytes = 0;
	u32    padding[8] = {};
};

static MdtVector3& MdtiLoadPosition(float* vertices, u32 vertex_stride_bytes, u32 index) {
	return *(MdtVector3*)((u8*)vertices + index * vertex_stride_bytes);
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
	mesh.index_count         = source_index_count;
	mesh.vertex_stride_bytes = source_mesh_desc.vertex_stride_bytes;
	
	for (u32 geometry_index = 0, result_vertex_offset = 0, result_index_offset = 0; geometry_index < source_mesh_desc.geometry_desc_count; geometry_index += 1) {
		auto& geometry_desc = source_mesh_desc.geometry_descs[geometry_index];
		
		memcpy((u8*)mesh.vertices + result_vertex_offset * mesh.vertex_stride_bytes, geometry_desc.vertices, geometry_desc.vertex_count * mesh.vertex_stride_bytes);
		result_vertex_offset += geometry_desc.vertex_count;
		
		memcpy(mesh.indices + result_index_offset, geometry_desc.indices, geometry_desc.index_count * sizeof(u32));
		result_index_offset += geometry_desc.index_count;
	}
	
	return mesh;
}

struct MdtiMeshletBuildResult {
	MdtMeshletGroup* meshlet_group = nullptr;
	MdtMeshlet* meshlets = nullptr;
	MdtMeshletTriangle* meshlet_triangles = nullptr;
	u32* meshlet_vertex_indices = nullptr;
	u32 meshlet_count = 0;
	u32 meshlet_triangle_count = 0;
	u32 vertex_indices_count = 0;
};

struct MdtiMeshletBuildTriangleRange {
	u32 offset = 0;
	u32 count  = 0;
};

static void MdtiRadixSortComputePrefixSum(u32* prefix_sum_begin, u32* prefix_sum_end) {
	u32 prefix_sum = 0;
	for (; prefix_sum_begin != prefix_sum_end; prefix_sum_begin += 1) {
		u32 count = *prefix_sum_begin;
		*prefix_sum_begin = prefix_sum;
		prefix_sum += count;
	}
}

static void MdtiRadixSortFirstPass(u32* codes, u32* result_order, u32* prefix_sum, u32 count) {
	for (u32 i = 0; i < count; i += 1) {
		u32 new_index = prefix_sum[codes[i] & 0x7FF]++;
		result_order[new_index] = i;
	}
}

static void MdtiRadixSortPass(u32* codes, u32* source_order, u32* result_order, u32* prefix_sum, u32 offset, u32 count) {
	for (u32 i = 0; i < count; i += 1) {
		u32 order_i = source_order[i];
		u32 new_index = prefix_sum[(codes[order_i] >> offset) & 0x7FF]++;
		result_order[new_index] = order_i;
	}
}

static void MdtiRadixSort32(u32* codes, u32* order, u32* order_swap, u32 count) {
	u32 prefix_sum[1024 * 5] = {};
	for (u32 i = 0; i < count; i += 1) {
		u32 code = codes[i];
		prefix_sum[((code >>  0) & 0x7FF) + 0]    += 1;
		prefix_sum[((code >> 11) & 0x7FF) + 2048] += 1;
		prefix_sum[((code >> 22)        ) + 4096] += 1;
	}
	
	MdtiRadixSortComputePrefixSum(prefix_sum +    0, prefix_sum + 2048);
	MdtiRadixSortComputePrefixSum(prefix_sum + 2048, prefix_sum + 4096);
	MdtiRadixSortComputePrefixSum(prefix_sum + 4096, prefix_sum + 5120);
	
	MdtiRadixSortFirstPass(codes, order, prefix_sum, count);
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
	}
	
	if (is_used_0 == 0xFF) { is_used_0 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_0] = i0; is_vertex_used[i0] = is_used_0; }
	if (is_used_1 == 0xFF) { is_used_1 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_1] = i1; is_vertex_used[i1] = is_used_1; }
	if (is_used_2 == 0xFF) { is_used_2 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_2] = i2; is_vertex_used[i2] = is_used_2; }
	
	meshlet_triangle_count += 1;
}

static MdtiMeshletBuildResult MdtiBuildMeshlets(const MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, u32 target_triangle_count, u32 target_vertex_count) {
	MDT_PROFILER_SCOPE("MdtiBuildMeshlets");
	
	u32 triangle_count = mesh.index_count / 3;
	u32 max_meshlet_count = MdtiMax(MdtiDivideAndRoundUp(triangle_count, target_triangle_count), MdtiDivideAndRoundUp(mesh.index_count, target_vertex_count));
	
	MdtiMeshletBuildResult result = {};
	result.meshlet_group          = MdtiAllocate<MdtMeshletGroup>(alloc, 1);
	result.meshlets               = MdtiAllocate<MdtMeshlet>(alloc, max_meshlet_count);
	result.meshlet_triangles      = MdtiAllocate<MdtMeshletTriangle>(alloc, triangle_count);
	result.meshlet_vertex_indices = MdtiAllocate<u32>(alloc, max_meshlet_count * target_vertex_count);
	result.meshlet_count          = 0;
	
	u8* is_vertex_used = MdtiAllocateMemset<u8>(alloc, mesh.vertex_count, 0xFF);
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
	
	// TODO: Build meshlets for each geometry separately.
	MdtiRadixSort32(build_scratch_1, build_scratch_0, build_scratch_4, triangle_count);
	MdtiRadixSort32(build_scratch_2, build_scratch_1, build_scratch_4, triangle_count);
	MdtiRadixSort32(build_scratch_3, build_scratch_2, build_scratch_4, triangle_count);
	u32* triangle_order[3] = { build_scratch_0, build_scratch_1, build_scratch_2 };
	
	
	u32* meshlet_vertex_indices = result.meshlet_vertex_indices;
	auto* meshlet_triangles     = result.meshlet_triangles;
	
	u32 stack_size = 0;
	MdtiMeshletBuildTriangleRange stack[128];
	stack[stack_size++] = { 0, triangle_count };
	
	while (stack_size != 0) {
		auto range = stack[--stack_size];
		
		if (range.count <= target_triangle_count) {
			u32 meshlet_vertex_count   = 0;
			u32 meshlet_triangle_count = 0;
			
			bool is_valid_meshlet = true;
			for (u32 i = range.offset; i < range.offset + range.count; i += 1) {
				u32 triangle_index = triangle_order[0][i];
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
				
				meshlet_triangles[meshlet_triangle_count++] = { is_used_0, is_used_1, is_used_2 };
			}
			MdtiClearVertexUsageMask(is_vertex_used, meshlet_vertex_indices, meshlet_vertex_count);
			
			
			if (is_valid_meshlet) {
				MdtMeshlet meshlet = {};
				meshlet.begin_vertex_indices_index    = (u32)(meshlet_vertex_indices - result.meshlet_vertex_indices);
				meshlet.begin_meshlet_triangles_index = (u32)(meshlet_triangles      - result.meshlet_triangles);
				meshlet.end_vertex_indices_index      = meshlet.begin_vertex_indices_index    + meshlet_vertex_count;
				meshlet.end_meshlet_triangles_index   = meshlet.begin_meshlet_triangles_index + meshlet_triangle_count;
				result.meshlets[result.meshlet_count++] = meshlet;
				
				meshlet_vertex_indices += meshlet_vertex_count;
				meshlet_triangles      += meshlet_triangle_count;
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
		
		
		u32* split_order = triangle_order[split_axis] + range.offset;
		u8* is_right_side = (u8*)build_scratch_3;
		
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
			
			// TODO: Swap the pointers.
			memcpy(order, scratch_order, range.count * sizeof(u32));
		}
		
		
		// TODO: Handle overflow.
		MDT_ASSERT(stack_size + 2 <= 128);
		stack[stack_size++] = { range.offset, split_index };
		stack[stack_size++] = { range.offset + split_index, range.count - split_index };
	}
	
	if (result.meshlet_count != 0) {
		auto& meshlet = result.meshlets[result.meshlet_count - 1];
		result.meshlet_triangle_count = meshlet.end_meshlet_triangles_index;
		result.vertex_indices_count   = meshlet.end_vertex_indices_index;
	}
	
	MdtiDeallocate(alloc, is_vertex_used);
	MdtiDeallocate(alloc, triangle_aabbs);
	MdtiDeallocate(alloc, build_scratch_0);
	MdtiDeallocate(alloc, build_scratch_1);
	MdtiDeallocate(alloc, build_scratch_2);
	MdtiDeallocate(alloc, build_scratch_3);
	MdtiDeallocate(alloc, build_scratch_4);
	
	
	auto meshlet_group_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
	auto meshlet_group_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
	
	for (u32 meshlet_index = 0; meshlet_index < result.meshlet_count; meshlet_index += 1) {
		auto& meshlet = result.meshlets[meshlet_index];
		
		auto meshlet_aabb_min = MdtVector3{ +FLT_MAX, +FLT_MAX, +FLT_MAX };
		auto meshlet_aabb_max = MdtVector3{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
		
		for (u32 i = meshlet.begin_vertex_indices_index; i < meshlet.end_vertex_indices_index; i += 1) {
			u32 index = result.meshlet_vertex_indices[i];
			
			auto& position = MdtiLoadPosition(mesh.vertices, mesh.vertex_stride_bytes, index);
			meshlet_aabb_min = MdtiVectorMin(meshlet_aabb_min, position);
			meshlet_aabb_max = MdtiVectorMax(meshlet_aabb_max, position);
		}
		
		meshlet.aabb_min = meshlet_aabb_min;
		meshlet.aabb_max = meshlet_aabb_max;
		
		meshlet.current_level_error_metric.aabb_min = meshlet_aabb_min;
		meshlet.current_level_error_metric.aabb_max = meshlet_aabb_max;
		meshlet.current_level_error_metric.error    = 0.f;
		meshlet.current_level_meshlet_group_index   = u32_max;
		
		meshlet.geometry_index = 0;
		
		meshlet_group_aabb_min = MdtiVectorMin(meshlet_group_aabb_min, meshlet_aabb_min);
		meshlet_group_aabb_max = MdtiVectorMax(meshlet_group_aabb_max, meshlet_aabb_max);
	}
	
	{
		auto& meshlet_group = *result.meshlet_group;
		meshlet_group.aabb_min = meshlet_group_aabb_min;
		meshlet_group.aabb_max = meshlet_group_aabb_max;
		
		meshlet_group.error_metric.aabb_min = meshlet_group_aabb_min;
		meshlet_group.error_metric.aabb_max = meshlet_group_aabb_max;
		meshlet_group.error_metric.error    = FLT_MAX;
		
		meshlet_group.begin_meshlet_index = 0;
		meshlet_group.end_meshlet_index   = result.meshlet_count;
		
		meshlet_group.level_of_detail_index = 0;
	}
	
	for (u32 meshlet_index = 0; meshlet_index < result.meshlet_count; meshlet_index += 1) {
		auto& meshlet = result.meshlets[meshlet_index];
		meshlet.coarser_level_error_metric        = result.meshlet_group[0].error_metric;
		meshlet.coarser_level_meshlet_group_index = 0;
	}
	
	return result;
}

} // namespace MeshDecimationToolsInternal


void MdtBuildContinuousLod(const MdtContinuousLodBuildInputs* inputs, MdtContinuousLodBuildResult* result, const MdtSystemCallbacks* callbacks) {
	using namespace MeshDecimationToolsInternal;
	
	auto alloc = MdtiInitializeAllocator(callbacks);
	auto mesh = MdtiCreateMesh(&alloc, inputs->mesh);
	
	auto meshlets = MdtiBuildMeshlets(mesh, &alloc, inputs->meshlet_target_triangle_count, inputs->meshlet_target_vertex_count);
	
	auto* level = MdtiAllocate<MdtContinuousLodLevel>(&alloc, 1);
	level->begin_meshlet_groups_index = 0;
	level->end_meshlet_groups_index   = 1;
	level->begin_meshlets_index       = 0;
	level->end_meshlets_index         = meshlets.meshlet_count;
	
	result->meshlet_groups             = meshlets.meshlet_group;
	result->meshlets                   = meshlets.meshlets;
	result->meshlet_vertex_indices     = meshlets.meshlet_vertex_indices;
	result->meshlet_triangles          = meshlets.meshlet_triangles;
	result->vertices                   = mesh.vertices;
	result->levels                     = level;
	result->meshlet_group_count        = 1;
	result->meshlet_count              = meshlets.meshlet_count;
	result->meshlet_vertex_index_count = meshlets.vertex_indices_count;
	result->meshlet_triangle_count     = meshlets.meshlet_triangle_count;
	result->vertex_count               = mesh.vertex_count;
	result->level_count                = 1;
	
	MdtiDeallocate(&alloc, mesh.indices);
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
