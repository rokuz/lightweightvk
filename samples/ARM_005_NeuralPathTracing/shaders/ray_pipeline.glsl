#define traceRayBindless(tlasid, rayFlags, cullMask, sbtRecordOffset, sbtRecordStride, missIndex, origin, tMin, direction, tMax, payload) \
  traceRayEXT(kTLAS[nonuniformEXT(tlasid)], rayFlags, cullMask, sbtRecordOffset, sbtRecordStride, missIndex, origin, tMin, direction, tMax, payload)
