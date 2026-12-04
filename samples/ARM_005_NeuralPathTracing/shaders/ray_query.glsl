layout (set = 0, binding = 4) uniform accelerationStructureEXT kTLAS[];

#define rayQueryInitializeBindless(rayQuery, tlasid, rayFlags, cullMask, origin, tMin, direction, tMax) \
  rayQueryInitializeEXT(rayQuery, kTLAS[nonuniformEXT(tlasid)], rayFlags, cullMask, origin, tMin, direction, tMax)
