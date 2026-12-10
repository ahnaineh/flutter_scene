// Covers Material.receivesShadows: a material that opts out draws with its
// no-shadow shader while the frame still renders shadows, so it looks as if
// the sun cast none, and one that opts in is darkened by them.

@TestOn('vm')
library;

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

import 'support/gpu_available.dart';

const int _w = 96;
const int _h = 64;

// A cube over a ground plane under a sun, both drawn with [receives].
Future<Uint8List> _render({
  required bool castsShadow,
  required bool receives,
}) async {
  await Scene.initializeStaticResources();
  final scene = Scene()..antiAliasingMode = AntiAliasingMode.none;
  scene.add(
    Node(
      mesh: Mesh(
        CuboidGeometry(Vector3(1, 1, 1)),
        PhysicallyBasedMaterial()
          ..baseColorFactor = Vector4(0.8, 0.3, 0.2, 1)
          ..roughnessFactor = 0.6
          ..receivesShadows = receives,
      ),
    )..localTransform = Matrix4.translation(Vector3(0.3, 0.5, 0)),
  );
  scene.add(
    Node(
      mesh: Mesh(
        PlaneGeometry(width: 8, depth: 8),
        PhysicallyBasedMaterial()
          ..baseColorFactor = Vector4(0.6, 0.6, 0.6, 1)
          ..receivesShadows = receives,
      ),
    ),
  );
  scene.directionalLight = DirectionalLight(
    direction: Vector3(-0.5, -1, -0.3),
    castsShadow: castsShadow,
  );
  final recorder = ui.PictureRecorder();
  scene.render(
    PerspectiveCamera(
      position: Vector3(0, 1.5, 4),
      target: Vector3(0, 0.5, 0),
      fovNear: 0.1,
      fovFar: 50,
    ),
    ui.Canvas(recorder),
    viewport: ui.Rect.fromLTWH(0, 0, _w.toDouble(), _h.toDouble()),
    pixelRatio: 1.0,
  );
  final image = await recorder.endRecording().toImage(_w, _h);
  final bytes = (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
  image.dispose();
  return bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes);
}

// Mean absolute channel difference between two RGBA buffers.
double _meanDifference(Uint8List a, Uint8List b) {
  var sum = 0;
  for (var i = 0; i < a.length; i++) {
    sum += (a[i] - b[i]).abs();
  }
  return sum / a.length;
}

void main() {
  test(
    'a material that does not receive shadows draws as if none were cast',
    () async {
      final unshadowed = await _render(castsShadow: false, receives: true);
      final optedOut = await _render(castsShadow: true, receives: false);
      final shadowed = await _render(castsShadow: true, receives: true);

      // Opting out matches a sun that casts nothing.
      expect(_meanDifference(optedOut, unshadowed), lessThan(0.5));
      // Receiving shows the shadow.
      expect(_meanDifference(shadowed, unshadowed), greaterThan(1.0));
    },
    skip: gpuAvailable() ? false : 'needs a GPU',
  );
}
