import SwiftUI
import MetalKit

struct MetalSceneView: UIViewRepresentable {
    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.preferredFramesPerSecond = 30
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.clearColor = MTLClearColor(red: 0.49, green: 0.68, blue: 0.82, alpha: 1)
        view.delegate = context.coordinator

        let orbit = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Renderer.handleOrbitPan(_:)))
        orbit.maximumNumberOfTouches = 1
        view.addGestureRecognizer(orbit)

        let zoom = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Renderer.handleZoom(_:)))
        view.addGestureRecognizer(zoom)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}

    func makeCoordinator() -> Renderer {
        Renderer()
    }
}
