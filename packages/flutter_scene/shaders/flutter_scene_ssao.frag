// Screen-space ambient occlusion, evaluated from the camera linear-depth
// prepass.
//
// Reconstructs each pixel's view-space position and face normal from depth,
// then averages normalized angular obscurance over a world-space sampling
// radius. The output is a single occlusion factor in the red channel: 1 is
// unoccluded, 0 is fully occluded. A bilateral blur pass cleans up the
// per-pixel noise afterwards.
//
// The depth hierarchy and sampling follow McGuire et al., "Scalable Ambient
// Obscurance" (2012),
// https://research.nvidia.com/publication/scalable-ambient-obscurance.

uniform sampler2D linear_depth;

// Downsampled copies of the depth for the SAO mip chain (half, quarter, and
// eighth resolution). When the chain is disabled these are all bound to
// linear_depth and params2.y is 1, so the sample loop only ever reads level 0.
uniform sampler2D depth_mip1;
uniform sampler2D depth_mip2;
uniform sampler2D depth_mip3;
uniform highp sampler2D shadow_map;

uniform SsaoInfo {
  // x, y: occlusion target size in pixels. z, w: its reciprocal.
  vec4 viewport;
  // xy: the projection scale (see view_projection.glsl). z: near plane. w: far
  // plane.
  vec4 proj;
  // x: radius (world units). y: bias (world units). z: obscurance intensity.
  // w: projection scale (pixels per world unit at depth 1, or at any depth for
  // an orthographic camera).
  vec4 params;
  // x: sample count. y: mip level count. z: minimum horizon sine term.
  // w: final visibility power.
  vec4 params2;
  // x: immediate-neighbour detail intensity. yzw: unused.
  vec4 params3;
  // xyz: view-space direction toward the sun. w: the contact-shadow march
  // distance in world units, 0 when contact shadows are off.
  vec4 contact;
  // xy: the NDC position of the view axis. z: 1 for an orthographic camera.
  vec4 proj_offset;
  // Screen-space directional shadow parameters (inactive when shadow_dir.w <= 0).
  // xyz: world-space unit vector toward the sun. w: cascade count (0..4).
  highp vec4 shadow_dir;
  // x: depth bias, y: normal bias, z: softness, w: fade range.
  highp vec4 shadow_params;
  // x: shadow texel size (1 / cascade res), yz: cascade UV extent, w: columns.
  highp vec4 shadow_atlas;
  // xyzw: per-cascade world box sizes.
  highp vec4 shadow_boxes;
  // x: max shadow view distance, yzw: unused.
  highp vec4 shadow_limit;
  // View-space to world-space transform (camera basis + camera position).
  highp mat4 view_to_world;
  // Up to four directional shadow cascade world -> clip matrices.
  highp mat4 shadow_matrices[4];
}
ssao;

in vec2 v_uv;
out vec4 frag_color;

// Static loop bound so the sample loop is constant-bounded for the GLES
// 1.00 shader output (a uniform-bounded loop is rejected by conformant ES
// drivers); the dynamic sample count breaks out early.
#define MAX_SSAO_SAMPLES 32

const float kPi = 3.14159265359;
const float kNumericEpsilon = 0.0001;

#include <interleaved_gradient_noise.glsl>

#define AO_INFO ssao
#include <ssao_geometry.glsl>
#include <contact_shadow.glsl>

// Compares [receiver_depth] with the caster depth [p] filter radii from [uv] in
// one cascade's atlas tile. Returns 1 when lit.
float ScreenShadowTap(vec2 p, highp float radius, highp vec2 uv,
                      highp vec2 origin, highp vec2 extent, highp float texel,
                      highp float receiver_depth) {
  highp vec2 cuv = clamp(uv + p * radius, vec2(texel), vec2(1.0 - texel));
  highp vec2 atlas_uv = origin + vec2(cuv.x, 1.0 - cuv.y) * extent;
  highp float caster_depth = textureLod(shadow_map, atlas_uv, 0.0).r;
  return receiver_depth <= caster_depth ? 1.0 : 0.0;
}

// [ScreenShadowTap] over the four nearest shadow texels, blended by distance, so
// the result changes smoothly as the receiver moves between texels.
float ScreenShadowTapBilinear(vec2 p, highp float radius, highp vec2 uv,
                              highp vec2 origin, highp vec2 extent,
                              highp float texel, highp float receiver_depth) {
  highp vec2 cuv = clamp(uv + p * radius, vec2(texel), vec2(1.0 - texel));
  highp vec2 tile_tex = vec2(cuv.x, 1.0 - cuv.y) / texel - vec2(0.5);
  highp vec2 base = floor(tile_tex);
  highp vec2 f = tile_tex - base;
  highp vec2 cuv00 = (base + vec2(0.5)) * texel;
  highp vec2 atlas_uv00 = origin + cuv00 * extent;
  highp vec2 step_uv = texel * extent;

  highp float d00 = textureLod(shadow_map, atlas_uv00, 0.0).r;
  highp float d10 =
      textureLod(shadow_map, atlas_uv00 + vec2(step_uv.x, 0.0), 0.0).r;
  highp float d01 =
      textureLod(shadow_map, atlas_uv00 + vec2(0.0, step_uv.y), 0.0).r;
  highp float d11 = textureLod(shadow_map, atlas_uv00 + step_uv, 0.0).r;

  float s00 = receiver_depth <= d00 ? 1.0 : 0.0;
  float s10 = receiver_depth <= d10 ? 1.0 : 0.0;
  float s01 = receiver_depth <= d01 ? 1.0 : 0.0;
  float s11 = receiver_depth <= d11 ? 1.0 : 0.0;

  return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}

float EvaluateScreenSpaceSunShadow(highp vec3 view_pos, vec3 view_normal) {
  highp vec3 world_pos = (ssao.view_to_world * vec4(view_pos, 1.0)).xyz;
  vec3 world_normal = normalize(mat3(ssao.view_to_world) * view_normal);
  float ndotl = dot(world_normal, ssao.shadow_dir.xyz);
  if (ndotl <= 0.0) {
    // Surfaces facing away from the sun are in shadow; returning 0.0 matches
    // the shadowed receiver behind their silhouette so bilinear sampling
    // never bleeds a bright halo onto the cast shadow edge.
    return 0.0;
  }

  float ndotl_c = max(ndotl, 0.25);
  // Clamp slope tightly so reconstructed depth normals on fine foliage never
  // push the receiver far off the surface and cause frame-to-frame shimmer.
  float slope = min(sqrt(max(1.0 - ndotl_c * ndotl_c, 0.0)) /
                        (ndotl_c * ndotl_c),
                    2.0);
  highp float normal_offset =
      ssao.shadow_params.y + ssao.shadow_params.z * slope;
  highp vec3 biased = world_pos + world_normal * normal_offset;

  int count = int(ssao.shadow_dir.w + 0.5);
  highp float texel = ssao.shadow_atlas.x;
  highp vec2 extent = ssao.shadow_atlas.yz;
  highp float columns = ssao.shadow_atlas.w;

  highp vec3 chosen_proj = vec3(0.0);
  highp float chosen_box = 1.0;
  int chosen = -1;
  for (int c = 0; c < 4; c++) {
    if (c >= count) break;
    highp vec4 clip;
    highp float box;
    if (c == 0) {
      clip = ssao.shadow_matrices[0] * vec4(biased, 1.0);
      box = ssao.shadow_boxes.x;
    } else if (c == 1) {
      clip = ssao.shadow_matrices[1] * vec4(biased, 1.0);
      box = ssao.shadow_boxes.y;
    } else if (c == 2) {
      clip = ssao.shadow_matrices[2] * vec4(biased, 1.0);
      box = ssao.shadow_boxes.z;
    } else {
      clip = ssao.shadow_matrices[3] * vec4(biased, 1.0);
      box = ssao.shadow_boxes.w;
    }
    highp vec3 proj = clip.xyz / clip.w;
    highp vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x >= texel && uv.x <= 1.0 - texel && uv.y >= texel &&
        uv.y <= 1.0 - texel && proj.z >= 0.0 && proj.z <= 1.0) {
      chosen = c;
      chosen_proj = proj;
      chosen_box = box;
      break;
    }
  }
  if (chosen < 0) {
    return 1.0;
  }

  highp vec2 uv = chosen_proj.xy * 0.5 + 0.5;
  highp float receiver_depth =
      chosen_proj.z - ssao.shadow_params.x / (7.0 * chosen_box);
  highp float fc = float(chosen);
  highp vec2 origin =
      vec2(mod(fc, columns), floor((fc + 0.5) / columns)) * extent;
  highp float radius = max(ssao.shadow_params.z / chosen_box, texel);

  // Five taps settle a fully lit or fully shadowed receiver, and four bilinear
  // ones shape the penumbra. Unrotated, so the pattern holds still on a surface
  // as the camera pans instead of crawling with the pixel grid.
  float probe =
      ScreenShadowTap(vec2(0.0), radius, uv, origin, extent, texel,
                      receiver_depth) +
      ScreenShadowTap(vec2(-1.0, -1.0), radius, uv, origin, extent, texel,
                      receiver_depth) +
      ScreenShadowTap(vec2(1.0, -1.0), radius, uv, origin, extent, texel,
                      receiver_depth) +
      ScreenShadowTap(vec2(-1.0, 1.0), radius, uv, origin, extent, texel,
                      receiver_depth) +
      ScreenShadowTap(vec2(1.0, 1.0), radius, uv, origin, extent, texel,
                      receiver_depth);
  float shadow = probe * 0.2;
  if (probe >= 0.5 && probe <= 4.5) {
    float lit =
        ScreenShadowTapBilinear(vec2(-0.7071, -0.7071), radius, uv, origin,
                                extent, texel, receiver_depth) +
        ScreenShadowTapBilinear(vec2(0.7071, -0.7071), radius, uv, origin,
                                extent, texel, receiver_depth) +
        ScreenShadowTapBilinear(vec2(-0.7071, 0.7071), radius, uv, origin,
                                extent, texel, receiver_depth) +
        ScreenShadowTapBilinear(vec2(0.7071, 0.7071), radius, uv, origin,
                                extent, texel, receiver_depth);
    shadow = lit * 0.25;
  }

  if (chosen == count - 1 && ssao.shadow_params.w > 0.0) {
    highp float fade = ssao.shadow_params.w / chosen_box;
    vec2 edge = smoothstep(vec2(0.0), vec2(fade), uv) *
                smoothstep(vec2(0.0), vec2(fade), vec2(1.0) - uv);
    shadow = mix(1.0, shadow, edge.x * edge.y);
  }
  highp float limit = ssao.shadow_limit.x;
  if (limit > 0.0) {
    highp float width = max(ssao.shadow_params.w, limit * 0.1);
    float dist_fade = smoothstep(limit - width, limit, view_pos.z);
    shadow = mix(shadow, 1.0, dist_fade);
  }
  return shadow;
}

float SampleObscurance(vec3 normal, vec3 delta, float falloff_scale,
                       float horizon) {
  float distance2 = dot(delta, delta);
  float normal_dot_delta =
      dot(normal, delta) * inversesqrt(max(distance2, kNumericEpsilon));
  float falloff = max(0.0, 1.0 + distance2 * falloff_scale);
  return max(0.0, normal_dot_delta - horizon) * falloff;
}

void main() {
  float radius = ssao.params.x;
  float bias = ssao.params.y;
  float intensity = ssao.params.z;
  float proj_scale = ssao.params.w;
  int sample_count = int(ssao.params2.x);
  int mip_levels = int(ssao.params2.y);
  float horizon_angle = ssao.params2.z;
  float power = ssao.params2.w;
  float detail = ssao.params3.x;
  float far = ssao.proj.w;

  vec3 origin = ViewPositionAt(v_uv, 0);

  // Background texels (no geometry) are unoccluded.
  if (origin.z >= far) {
    frag_color = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }

  vec3 normal = ReconstructNormal(v_uv, origin);

  // Screen-space disk radius: the world radius projected to this depth.
  // Keep the full radius at viewport boundaries. Depth sampling clamps there,
  // so the same normalized kernel remains stable without a separate output
  // fade or a boundary-dependent change in contact strength.
  float screen_radius = 0.85 * proj_scale * radius /
                        ViewProjectionDepthFactor(origin.z, ssao.proj_offset.xyz);

  // A non-repeating pixel hash avoids the screen-aligned 4x4 phase pattern
  // that survives filtering as horizontal and vertical bands.
  float noise = InterleavedGradientNoise(gl_FragCoord.xy);
  float rotation = noise * 2.0 * kPi;

  float contact_visibility = 1.0;
  if (ssao.shadow_dir.w > 0.5) {
    float sun_shadow = EvaluateScreenSpaceSunShadow(origin, normal);
    contact_visibility = min(contact_visibility, sun_shadow);
  }
  // Skip the 8-step contact-shadow ray march on pixels already in sun shadow.
  if (ssao.contact.w > 0.0 && contact_visibility > 0.05) {
    contact_visibility = min(
        contact_visibility,
        MarchContactShadow(
            origin, InterleavedGradientNoise(gl_FragCoord.xy + vec2(47.0, 17.0))));
  }
  float spiral_turns = sample_count <= 8 ? 3.0
      : (sample_count <= 12 ? 5.0 : (sample_count <= 20 ? 7.0 : 14.0));

  float radius2 = radius * radius;
  float falloff_scale = -1.0 / max(radius2, kNumericEpsilon);
  float horizon = horizon_angle + max(bias, 0.0) / max(radius, kNumericEpsilon);
  float sum = 0.0;
  float weight_sum = 0.0;
  for (int i = 0; i < MAX_SSAO_SAMPLES; i++) {
    if (i >= sample_count) {
      break;
    }
    // The linear radial progression and prime-ish turn counts follow the SAO
    // reference kernel. Unlike sqrt spacing, this retains enough close taps to
    // resolve contact occlusion without amplifying distant depth variation.
    float sample_radius = (float(i) + 0.5) / float(sample_count);
    float theta = sample_radius * spiral_turns * 2.0 * kPi + rotation;
    float pixel_radius = sample_radius * screen_radius;
    // Fade subpixel support continuously instead of dropping taps as the
    // projected kernel shrinks. The one-pixel floor keeps depth taps distinct
    // enough for nearest sampling while the support removes their influence.
    float sample_support = smoothstep(0.0, 1.0, pixel_radius);
    pixel_radius = max(1.0, pixel_radius);
    vec2 offset = vec2(cos(theta), sin(theta)) * pixel_radius;
    vec2 sample_uv = v_uv + offset * ssao.viewport.zw;

    // Read the depth from a coarser level as the sample gets further away, so
    // far taps read pre-reduced depth (cache-friendly) and, with a full-
    // resolution level 0, near geometry is not contaminated by the surface
    // behind it where the projection compresses depth. Level 0 when the chain
    // is disabled (mip_levels <= 1).
    int level = 0;
    if (mip_levels > 1) {
      level = clamp(
          int(floor(log2(max(1.0, pixel_radius)))) - 3, 0, mip_levels - 1);
    }
    vec3 q = ViewPositionAt(sample_uv, level);
    vec3 v = q - origin;
    float reduce = clamp(
        max(0.0, -v.z) * (-1.0 / max(radius, kNumericEpsilon)) + 2.0,
        0.0, 1.0);
    float weight = 0.6 * reduce + 0.4;
    sum += SampleObscurance(normal, v, falloff_scale, horizon) * weight *
        sample_support;
    weight_sum += weight;
  }

  // Immediate neighbours recover tight contact detail before the wide kernel
  // is filtered. Rotating by the pixel hash removes screen-axis alignment
  // so curvature under perspective projection does not produce coherent
  // horizontal or vertical stripes on planar surfaces.
  float detail_sum = 0.0;
  if (detail > 0.0) {
    vec2 rot_x = vec2(cos(rotation), sin(rotation));
    vec2 rot_y = vec2(-rot_x.y, rot_x.x);
    vec3 q0 = ViewPositionAt(v_uv + rot_x * ssao.viewport.zw, 0);
    vec3 q1 = ViewPositionAt(v_uv - rot_x * ssao.viewport.zw, 0);
    vec3 q2 = ViewPositionAt(v_uv + rot_y * ssao.viewport.zw, 0);
    vec3 q3 = ViewPositionAt(v_uv - rot_y * ssao.viewport.zw, 0);
    detail_sum += SampleObscurance(
        normal, q0 - origin, falloff_scale * 4.0, horizon);
    detail_sum += SampleObscurance(
        normal, q1 - origin, falloff_scale * 4.0, horizon);
    detail_sum += SampleObscurance(
        normal, q2 - origin, falloff_scale * 4.0, horizon);
    detail_sum += SampleObscurance(
        normal, q3 - origin, falloff_scale * 4.0, horizon);
  }

  float wide_obscurance = weight_sum > 0.0 ? sum / weight_sum : 0.0;
  // Both terms are means. `detail` is therefore the additive strength of the
  // four-neighbour mean before `intensity` scales their combined obscurance.
  float obscurance = wide_obscurance + detail * detail_sum * 0.25;
  // The estimator's raw mean reads weak, so it is normalized to the tuned
  // strength here and intensity 1.0 is the calibrated default (matching the
  // ground-truth shader's convention).
  obscurance = min(intensity * 2.0 * obscurance, 0.98);
  float ao = pow(clamp(1.0 - obscurance, 0.0, 1.0), power);

  frag_color = vec4(ao, contact_visibility, ao, 1.0);
}
