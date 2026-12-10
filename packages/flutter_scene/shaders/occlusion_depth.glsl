// The view depth a half-resolution occlusion texel was computed at, packed
// into two [0, 1] channels, so a full-resolution receiver can tell which
// texels lie on its own surface.
//
// Depth is stored on a log scale: the step between codes is a fixed fraction
// of the depth (about 1 / 7900), whatever the camera's clip range.

// log2 of the farthest depth the packing can represent, 4096 units.
const highp float kOcclusionDepthRange = 12.0;

highp float OcclusionDepthCode(highp float view_depth) {
  return clamp(log2(1.0 + max(view_depth, 0.0)) / kOcclusionDepthRange, 0.0,
               1.0);
}

vec2 PackOcclusionDepth(highp float view_depth) {
  highp float code = floor(OcclusionDepthCode(view_depth) * 65535.0 + 0.5);
  highp float high = floor(code / 256.0);
  return vec2(high, code - high * 256.0) / 255.0;
}

highp float UnpackOcclusionDepthCode(highp vec2 packed_depth) {
  return dot(floor(packed_depth * 255.0 + 0.5), vec2(256.0, 1.0)) / 65535.0;
}
