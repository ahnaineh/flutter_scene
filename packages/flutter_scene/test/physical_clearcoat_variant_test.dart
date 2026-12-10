// Covers the lean clearcoat shader: which materials qualify for it, and that
// one drawn with it looks the same as with the full physical shader.

@TestOn('vm')
library;

import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_scene/src/material/physical_material.dart';
import 'package:flutter_scene/src/material/physical_material_variant.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

import 'support/gpu_available.dart';
import 'support/render_pixels.dart';

/// An index of refraction that needs the full shader but looks like the 1.5
/// the lean one is built for.
const double _full = 1.50001;

/// Two lacquered spheres under a sun and the default studio environment.
Future<Uint8List> _lacquer({
  required double ior,
  double clearcoat = 1,
  Vector4? emissive,
  bool areaLight = false,
}) async {
  await Scene.initializeStaticResources();
  await Scene.preload(physicalMaterials: true);
  final scene = Scene()
    ..antiAliasingMode = AntiAliasingMode.none
    ..directionalLight = DirectionalLight(direction: Vector3(-0.4, -0.6, -1));
  for (final (x, metallic) in [(-0.8, 0.0), (0.8, 0.7)]) {
    scene.add(
      Node(
        mesh: Mesh(
          SphereGeometry(radius: 0.75),
          PhysicallyBasedMaterial()
            ..baseColorFactor = Vector4(0.1, 0.4, 0.2, 1)
            ..metallicFactor = metallic
            ..roughnessFactor = 0.6
            ..emissiveFactor = emissive ?? Vector4.zero()
            ..ior = ior
            ..clearcoat = clearcoat
            ..clearcoatRoughness = 0.15,
        ),
      )..localTransform = Matrix4.translation(Vector3(x, 0, 0)),
    );
  }
  if (areaLight) {
    scene.add(
      Node()
        ..localTransform = Matrix4.translation(Vector3(0, 0.5, 2.5))
        ..addComponent(
          RectAreaLightComponent(
            RectAreaLight(intensity: 4, width: 1.5, height: 0.5),
          ),
        ),
    );
  }
  return renderPixels(
    scene,
    PerspectiveCamera(
      position: Vector3(0, 0, 4),
      target: Vector3.zero(),
      fovNear: 0.1,
      fovFar: 20,
    ),
  );
}

/// Renders until the picture stops changing: the default environment is still
/// filling in over a process's first frames.
Future<void> _settle() async {
  var previous = await _lacquer(ior: _full);
  var unchanged = 0;
  for (var i = 0; i < 60 && unchanged < 4; i++) {
    final next = await _lacquer(ior: _full);
    unchanged = meanDifference(next, previous) == 0 ? unchanged + 1 : 0;
    previous = next;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final skip = gpuAvailable() ? false : 'needs a GPU';

  test('a clearcoat with no other extension qualifies', () {
    bool lean(PhysicalMaterialDescriptor d) =>
        PhysicalMaterialVariant.isClearcoatOnly(d);

    expect(
      lean(PhysicalMaterialDescriptor(clearcoat: 1, clearcoatRoughness: 0.2)),
      isTrue,
    );
    expect(
      lean(
        PhysicalMaterialDescriptor(clearcoat: 1, emissive: Vector4(1, 0, 0, 1)),
      ),
      isTrue,
    );

    // Anything the lean shader has no input for needs the full one.
    for (final (name, descriptor) in [
      ('no clearcoat', PhysicalMaterialDescriptor()),
      ('ior', PhysicalMaterialDescriptor(clearcoat: 1, ior: 1.4)),
      ('specular', PhysicalMaterialDescriptor(clearcoat: 1, specular: 0.5)),
      (
        'specular color',
        PhysicalMaterialDescriptor(
          clearcoat: 1,
          specularColor: Vector4(1, 0.5, 1, 1),
        ),
      ),
      (
        'sheen',
        PhysicalMaterialDescriptor(
          clearcoat: 1,
          sheenColor: Vector4(0, 0, 0.1, 1),
        ),
      ),
      (
        'transmission',
        PhysicalMaterialDescriptor(clearcoat: 1, transmission: 0.1),
      ),
      (
        'diffuse transmission',
        PhysicalMaterialDescriptor(clearcoat: 1, diffuseTransmission: 0.1),
      ),
      (
        'iridescence',
        PhysicalMaterialDescriptor(clearcoat: 1, iridescence: 0.1),
      ),
      ('anisotropy', PhysicalMaterialDescriptor(clearcoat: 1, anisotropy: -1)),
    ]) {
      expect(lean(descriptor), isFalse, reason: name);
    }
  });

  test('the lean shader draws what the full one does', () async {
    await _settle();
    // The coat is visible, or the comparisons below say nothing.
    expect(
      meanDifference(
        await _lacquer(ior: _full),
        await _lacquer(ior: _full, clearcoat: 0),
      ),
      greaterThan(1),
    );

    for (final (name, emissive, areaLight) in [
      ('sun and sky', null, false),
      ('emissive', Vector4(0.2, 0.1, 0, 1), false),
      ('area light', null, true),
    ]) {
      final lean = await _lacquer(
        ior: 1.5,
        emissive: emissive,
        areaLight: areaLight,
      );
      final full = await _lacquer(
        ior: _full,
        emissive: emissive,
        areaLight: areaLight,
      );
      // The full shader reads a flat normal from an 8-bit placeholder, which
      // is a hair off the true one.
      expect(changedFraction(lean, full, threshold: 4), 0, reason: name);
    }
  }, skip: skip);
}
