// Covers how the sun's shadow sampling reacts to features compiled out of the
// lit shaders: a compiled-out filter falls back to the default one, and a
// build without cascade selection draws one cascade.

import 'package:flutter_scene/src/generated_assets/lighting_features.dart';
import 'package:flutter_scene/src/light.dart'
    show
        DirectionalShadowFilter,
        effectiveDirectionalShadowCascadeCount,
        effectiveDirectionalShadowFilter;
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('every filter draws as itself when nothing is compiled out', () {
    for (final filter in DirectionalShadowFilter.values) {
      expect(effectiveDirectionalShadowFilter(filter, const {}), filter);
    }
  });

  test('a compiled-out filter falls back to the default filter', () {
    expect(
      effectiveDirectionalShadowFilter(DirectionalShadowFilter.pcss, {
        LightingFeature.pcssShadows,
      }),
      DirectionalShadowFilter.rotatedPoisson,
    );
    expect(
      effectiveDirectionalShadowFilter(DirectionalShadowFilter.bilinearPcf, {
        LightingFeature.bilinearShadows,
      }),
      DirectionalShadowFilter.rotatedPoisson,
    );
    // The other filters keep their sampling.
    for (final filter in [
      DirectionalShadowFilter.rotatedPoisson,
      DirectionalShadowFilter.fixedPcf,
    ]) {
      expect(
        effectiveDirectionalShadowFilter(filter, {
          LightingFeature.pcssShadows,
          LightingFeature.bilinearShadows,
        }),
        filter,
      );
    }
  });

  test('the cascade count is clamped, and one without cascade selection', () {
    for (final (asked, drawn) in [(0, 1), (1, 1), (3, 3), (4, 4), (9, 4)]) {
      expect(effectiveDirectionalShadowCascadeCount(asked, const {}), drawn);
    }
    for (final asked in [0, 1, 2, 4, 9]) {
      expect(
        effectiveDirectionalShadowCascadeCount(asked, {
          LightingFeature.shadowCascades,
        }),
        1,
      );
    }
  });
}
