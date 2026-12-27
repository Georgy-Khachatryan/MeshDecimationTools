#include "MeshDecimationTools.h"

#include <string.h>
#include <stdlib.h>
#include <float.h>

namespace MeshDecimationToolsInternal
{
using u8  = uint8_t;
using u32 = uint32_t;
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

static MdtiMeshletBuildResult MdtiBuildMeshlets(const MdtiMesh& mesh, MdtAllocatorCallbacks* alloc, u32 target_triangle_count, u32 target_vertex_count) {
	u32 max_meshlet_count = MdtiMax(MdtiDivideAndRoundUp(mesh.index_count / 3, target_triangle_count), MdtiDivideAndRoundUp(mesh.index_count, target_vertex_count));
	
	MdtiMeshletBuildResult result = {};
	result.meshlet_group          = MdtiAllocate<MdtMeshletGroup>(alloc, 1);
	result.meshlets               = MdtiAllocate<MdtMeshlet>(alloc, max_meshlet_count);
	result.meshlet_triangles      = MdtiAllocate<MdtMeshletTriangle>(alloc, mesh.index_count / 3);
	result.meshlet_vertex_indices = MdtiAllocate<u32>(alloc, max_meshlet_count * target_vertex_count);
	result.meshlet_count          = 0;
	
	u8* is_vertex_used = MdtiAllocateMemset<u8>(alloc, mesh.vertex_count, 0xFF);
	
	u32 meshlet_vertex_count   = 0;
	u32 meshlet_triangle_count = 0;
	u32* meshlet_vertex_indices = result.meshlet_vertex_indices;
	auto* meshlet_triangles     = result.meshlet_triangles;
	
	for (u32 i = 0; i < mesh.index_count; i += 3) {
		u32 i0 = mesh.indices[i + 0];
		u32 i1 = mesh.indices[i + 1];
		u32 i2 = mesh.indices[i + 2];
		
		u8 is_used_0 = is_vertex_used[i0];
		u8 is_used_1 = is_vertex_used[i1];
		u8 is_used_2 = is_vertex_used[i2];
		
		u32 new_vertex_count = (is_used_0 == 0xFF ? 1u : 0u) + (is_used_1 == 0xFF ? 1u : 0u) + (is_used_2 == 0xFF ? 1u : 0u);
		if (meshlet_triangle_count + 1 > target_triangle_count || meshlet_vertex_count + new_vertex_count > target_vertex_count) {
			MdtMeshlet meshlet = {};
			meshlet.begin_vertex_indices_index    = (u32)(meshlet_vertex_indices - result.meshlet_vertex_indices);
			meshlet.begin_meshlet_triangles_index = (u32)(meshlet_triangles      - result.meshlet_triangles);
			meshlet.end_vertex_indices_index      = meshlet.begin_vertex_indices_index    + meshlet_vertex_count;
			meshlet.end_meshlet_triangles_index   = meshlet.begin_meshlet_triangles_index + meshlet_triangle_count;
			result.meshlets[result.meshlet_count++] = meshlet;
			
			for (u32 vertex_index = 0; vertex_index < meshlet_vertex_count; vertex_index += 1) {
				is_vertex_used[meshlet_vertex_indices[vertex_index]] = 0xFF;
			}
			meshlet_vertex_indices += meshlet_vertex_count;
			meshlet_triangles      += meshlet_triangle_count;
			
			meshlet_vertex_count   = 0;
			meshlet_triangle_count = 0;
			
			is_used_0 = 0xFF;
			is_used_1 = 0xFF;
			is_used_2 = 0xFF;
		}
		
		if (is_used_0 == 0xFF) { is_used_0 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_0] = i0; is_vertex_used[i0] = is_used_0; }
		if (is_used_1 == 0xFF) { is_used_1 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_1] = i1; is_vertex_used[i1] = is_used_1; }
		if (is_used_2 == 0xFF) { is_used_2 = (u8)meshlet_vertex_count++; meshlet_vertex_indices[is_used_2] = i2; is_vertex_used[i2] = is_used_2; }
		
		meshlet_triangles[meshlet_triangle_count++] = { is_used_0, is_used_1, is_used_2 };
	}
	
	if (meshlet_triangle_count != 0) {
		MdtMeshlet meshlet = {};
		meshlet.begin_vertex_indices_index    = (u32)(meshlet_vertex_indices - result.meshlet_vertex_indices);
		meshlet.begin_meshlet_triangles_index = (u32)(meshlet_triangles      - result.meshlet_triangles);
		meshlet.end_vertex_indices_index      = meshlet.begin_vertex_indices_index    + meshlet_vertex_count;
		meshlet.end_meshlet_triangles_index   = meshlet.begin_meshlet_triangles_index + meshlet_triangle_count;
		result.meshlets[result.meshlet_count++] = meshlet;
	}
	
	if (result.meshlet_count != 0) {
		auto& meshlet = result.meshlets[result.meshlet_count - 1];
		result.meshlet_triangle_count = meshlet.end_meshlet_triangles_index;
		result.vertex_indices_count   = meshlet.end_vertex_indices_index;
	}
	
	MdtiDeallocate(alloc, is_vertex_used);
	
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
