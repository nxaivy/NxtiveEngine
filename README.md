# NxtiveEngine

A native iOS Metal rendering testbed. No third-party game engine.

## Current test scene

- Flat baseplate
- Vertical pillar
- Directional sunlight
- Real-time shadow map rendered in a dedicated depth pass
- MetalKit presentation at 30 FPS

## Build

Open `NxtiveEngine.xcodeproj` in Xcode and run the `NxtiveEngine` scheme on an iPhone.

The GitHub Actions workflow builds an unsigned app and packages it as an unsigned IPA. An unsigned IPA is not directly installable by iOS; it must be signed before installation.

## Rendering path

1. Render the baseplate and pillar from the directional light into a 2048×2048 depth texture.
2. Render the scene from the camera.
3. Compare each visible fragment against the shadow map and apply directional diffuse lighting.

The initial scene is deliberately small so the shadow implementation can be inspected before adding terrain, streaming, or volumetric clouds.
