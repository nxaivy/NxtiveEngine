import SwiftUI
import MetalKit

private final class CameraJoystick: UIView {
    var onMove: ((CGFloat, CGFloat) -> Void)?
    private let thumb = UIView()

    init() {
        super.init(frame: .zero)
        backgroundColor = UIColor.white.withAlphaComponent(0.13)
        layer.borderColor = UIColor.white.withAlphaComponent(0.42).cgColor
        layer.borderWidth = 1
        layer.cornerRadius = 42
        thumb.backgroundColor = UIColor.white.withAlphaComponent(0.78)
        thumb.layer.cornerRadius = 15
        addSubview(thumb)
        addGestureRecognizer(UIPanGestureRecognizer(target: self, action: #selector(drag(_:))))
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override func layoutSubviews() {
        super.layoutSubviews()
        if thumb.center == .zero {
            thumb.frame = CGRect(x: bounds.midX - 15, y: bounds.midY - 15, width: 30, height: 30)
        }
    }

    @objc private func drag(_ gesture: UIPanGestureRecognizer) {
        let delta = gesture.translation(in: self)
        gesture.setTranslation(.zero, in: self)
        let radius: CGFloat = 25
        let x = max(-radius, min(radius, delta.x))
        let y = max(-radius, min(radius, delta.y))
        if gesture.state == .ended || gesture.state == .cancelled {
            UIView.animate(withDuration: 0.12) {
                self.thumb.center = CGPoint(x: self.bounds.midX, y: self.bounds.midY)
            }
            onMove?(0, 0)
        } else {
            thumb.center = CGPoint(x: bounds.midX + x, y: bounds.midY + y)
            onMove?(x / radius, y / radius)
        }
    }
}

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
        view.addGestureRecognizer(UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Renderer.handleZoom(_:))))

        let move = CameraJoystick()
        move.translatesAutoresizingMaskIntoConstraints = false
        move.onMove = { [weak renderer = context.coordinator] x, y in
            renderer?.handleJoystick(index: 0, x: Float(x), y: Float(y))
        }
        view.addSubview(move)

        let look = CameraJoystick()
        look.translatesAutoresizingMaskIntoConstraints = false
        look.onMove = { [weak renderer = context.coordinator] x, y in
            renderer?.handleJoystick(index: 1, x: Float(x), y: Float(y))
        }
        view.addSubview(look)

        NSLayoutConstraint.activate([
            move.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 24),
            move.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -28),
            move.widthAnchor.constraint(equalToConstant: 84),
            move.heightAnchor.constraint(equalToConstant: 84),
            look.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -24),
            look.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -28),
            look.widthAnchor.constraint(equalToConstant: 84),
            look.heightAnchor.constraint(equalToConstant: 84)
        ])
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}
    func makeCoordinator() -> Renderer { Renderer() }
}
