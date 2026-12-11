import Foundation
import Metal
import MetalKit
import UIKit
import simd

private struct Vertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
}

private struct FrameUniforms {
    var modelViewProjection: simd_float4x4
    var model: simd_float4x4
    var lightViewProjection: simd_float4x4
    var lightDirection: SIMD4<Float>
    var cameraPosition: SIMD4<Float>
}

private struct SkyUniforms {
    var inverseViewProjection: simd_float4x4
    var cameraPosition: SIMD4<Float>
    var sunDirection: SIMD4<Float>
}

final class Renderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let mainPipeline: MTLRenderPipelineState
    private let skyPipeline: MTLRenderPipelineState?
    private let shadowPipeline: MTLRenderPipelineState
    private let skyDepthState: MTLDepthStencilState?
    private let depthState: MTLDepthStencilState
    private let shadowDepthState: MTLDepthStencilState
    private let shadowSampler: MTLSamplerState
    private let vertices: MTLBuffer
    private let shadowTexture: MTLTexture
    private let cloudNoiseTexture: MTLTexture
    private let cloudNoiseSampler: MTLSamplerState
    private let vertexCount: Int
    private let lightDirection = simd_normalize(SIMD3<Float>(-0.48, 0.82, -0.31))
    private let cameraLock = NSLock()
    private var cameraYaw: Float = 0.675
    private var cameraPitch: Float = 0.62
    private var cameraLookPitch: Float = 0.0
    private var cameraDistance: Float = 13.5
    private var cameraTarget = SIMD3<Float>(0, 0.65, 0)

    override init() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let mainVertex = library.makeFunction(name: "sceneVertex"),
              let mainFragment = library.makeFunction(name: "sceneFragment"),
              let skyVertex = library.makeFunction(name: "skyVertex"),
              let skyFragment = library.makeFunction(name: "skyFragment"),
              let shadowVertex = library.makeFunction(name: "shadowVertex") else {
            fatalError("Metal initialization failed")
        }

        self.device = device
        self.commandQueue = queue

        guard let noiseFunction = library.makeFunction(name: "generateCloudNoise"),
              let noisePipeline = try? device.makeComputePipelineState(function: noiseFunction) else {
            fatalError("Cloud noise pipeline initialization failed")
        }
        let noiseDescriptor = MTLTextureDescriptor()
        noiseDescriptor.textureType = .type3D
        noiseDescriptor.pixelFormat = .rgba8Unorm
        noiseDescriptor.width = 64
        noiseDescriptor.height = 64
        noiseDescriptor.depth = 64
        noiseDescriptor.mipmapLevelCount = 1
        noiseDescriptor.sampleCount = 1
        noiseDescriptor.usage = [.shaderRead, .shaderWrite]
        noiseDescriptor.storageMode = .private
        guard let noiseTexture = device.makeTexture(descriptor: noiseDescriptor) else { fatalError("Cloud noise texture initialization failed") }
        self.cloudNoiseTexture = noiseTexture
        let noiseSamplerDescriptor = MTLSamplerDescriptor()
        noiseSamplerDescriptor.minFilter = .linear
        noiseSamplerDescriptor.magFilter = .linear
        noiseSamplerDescriptor.sAddressMode = .repeat
        noiseSamplerDescriptor.tAddressMode = .repeat
        noiseSamplerDescriptor.rAddressMode = .repeat
        guard let noiseSampler = device.makeSamplerState(descriptor: noiseSamplerDescriptor) else { fatalError("Cloud noise sampler initialization failed") }
        self.cloudNoiseSampler = noiseSampler
        
        let mesh = Self.makeSceneVertices()
        self.vertexCount = mesh.count
        guard let vertexBuffer = device.makeBuffer(bytes: mesh,
                                                   length: mesh.count * MemoryLayout<Vertex>.stride,
                                                   options: .storageModeShared) else {
            fatalError("Metal initialization failed")
        }
        self.vertices = vertexBuffer

        let shadowDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 2048, height: 2048, mipmapped: false)
        shadowDescriptor.usage = [.renderTarget, .shaderRead]
        shadowDescriptor.storageMode = .private
        guard let shadowTexture = device.makeTexture(descriptor: shadowDescriptor) else {
            fatalError("Metal initialization failed")
        }
        self.shadowTexture = shadowTexture

        let mainDescriptor = MTLRenderPipelineDescriptor()
        mainDescriptor.label = "Main scene pipeline"
        mainDescriptor.vertexFunction = mainVertex
        mainDescriptor.fragmentFunction = mainFragment
        mainDescriptor.vertexDescriptor = Self.vertexDescriptor()
        mainDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        mainDescriptor.depthAttachmentPixelFormat = .depth32Float
        guard let mainPipeline = try? device.makeRenderPipelineState(descriptor: mainDescriptor) else {
            fatalError("Metal initialization failed")
        }
        self.mainPipeline = mainPipeline

        let skyDescriptor = MTLRenderPipelineDescriptor()
        skyDescriptor.label = "Procedural sky with volumetric-style clouds"
        skyDescriptor.vertexFunction = skyVertex
        skyDescriptor.fragmentFunction = skyFragment
        skyDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        skyDescriptor.depthAttachmentPixelFormat = .depth32Float
        do {
            self.skyPipeline = try device.makeRenderPipelineState(descriptor: skyDescriptor)
        } catch {
            NSLog("NxtiveEngine: sky pipeline unavailable: %@", error.localizedDescription)
            self.skyPipeline = nil
        }

        let shadowDescriptorPipeline = MTLRenderPipelineDescriptor()
        shadowDescriptorPipeline.label = "Directional shadow-map pipeline"
        shadowDescriptorPipeline.vertexFunction = shadowVertex
        shadowDescriptorPipeline.vertexDescriptor = Self.vertexDescriptor()
        shadowDescriptorPipeline.depthAttachmentPixelFormat = .depth32Float
        guard let shadowPipeline = try? device.makeRenderPipelineState(descriptor: shadowDescriptorPipeline) else {
            fatalError("Metal initialization failed")
        }
        self.shadowPipeline = shadowPipeline

        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor) else {
            fatalError("Metal initialization failed")
        }
        self.depthState = depthState
        self.shadowDepthState = depthState

        let skyDepthDescriptor = MTLDepthStencilDescriptor()
        skyDepthDescriptor.depthCompareFunction = .always
        skyDepthDescriptor.isDepthWriteEnabled = false
        self.skyDepthState = device.makeDepthStencilState(descriptor: skyDepthDescriptor)
        if self.skyDepthState == nil {
            NSLog("NxtiveEngine: sky depth state unavailable")
        }

        let samplerDescriptor = MTLSamplerDescriptor()
        samplerDescriptor.minFilter = .linear
        samplerDescriptor.magFilter = .linear
        samplerDescriptor.mipFilter = .notMipmapped
        samplerDescriptor.compareFunction = .lessEqual
        samplerDescriptor.sAddressMode = .clampToEdge
        samplerDescriptor.tAddressMode = .clampToEdge
        guard let sampler = device.makeSamplerState(descriptor: samplerDescriptor) else {
            fatalError("Metal initialization failed")
        }
        self.shadowSampler = sampler

        super.init()

        // Generate the tileable 3D Perlin-Worley cloud volume once on the GPU.
        guard let noiseCommand = queue.makeCommandBuffer(),
              let noiseEncoder = noiseCommand.makeComputeCommandEncoder() else { fatalError("Cloud noise generation failed") }
        noiseEncoder.label = "Generate 3D cloud density volume"
        noiseEncoder.setComputePipelineState(noisePipeline)
        noiseEncoder.setTexture(noiseTexture, index: 0)
        let threadWidth = noisePipeline.threadExecutionWidth
        let threadHeight = max(1, noisePipeline.maxTotalThreadsPerThreadgroup / threadWidth)
        noiseEncoder.dispatchThreads(MTLSize(width: 64, height: 64, depth: 64),
                                     threadsPerThreadgroup: MTLSize(width: threadWidth, height: threadHeight, depth: 1))
        noiseEncoder.endEncoding()
        noiseCommand.commit()
        noiseCommand.waitUntilCompleted()
    }


    @objc func handleOrbitPan(_ recognizer: UIPanGestureRecognizer) {
        let delta = recognizer.translation(in: recognizer.view)
        recognizer.setTranslation(.zero, in: recognizer.view)
        cameraLock.lock()
        cameraYaw -= Float(delta.x) * 0.008
        cameraLookPitch = min(max(cameraLookPitch - Float(delta.y) * 0.008, -1.25), 1.25)
        cameraLock.unlock()
    }

    @objc func handleZoom(_ recognizer: UIPinchGestureRecognizer) {
        if recognizer.state == .changed {
            cameraLock.lock()
            cameraDistance = min(max(cameraDistance / Float(recognizer.scale), 5.0), 32.0)
            cameraLock.unlock()
            recognizer.scale = 1
        }
    }

    func handleJoystick(index: Int, x: Float, y: Float) {
        cameraLock.lock()
        if index == 0 {
            let forward = SIMD3<Float>(-sin(cameraYaw), 0, -cos(cameraYaw))
            let right = SIMD3<Float>(cos(cameraYaw), 0, -sin(cameraYaw))
            cameraTarget += (right * x + forward * -y) * 0.10
        } else {
            cameraYaw -= x * 0.035
            cameraLookPitch = min(max(cameraLookPitch - y * 0.028, -1.35), 1.35)
        }
        cameraLock.unlock()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let mainPass = view.currentRenderPassDescriptor,
              let commandBuffer = commandQueue.makeCommandBuffer() else { return }

        let aspect = Float(max(view.drawableSize.width, 1) / max(view.drawableSize.height, 1))
        cameraLock.lock()
        let yaw = cameraYaw
        let pitch = cameraPitch
        let lookPitch = cameraLookPitch
        let distance = cameraDistance
        cameraLock.unlock()
        let horizontalDistance = cos(pitch) * distance
        let cameraEye = cameraTarget + SIMD3<Float>(
            sin(yaw) * horizontalDistance,
            sin(pitch) * distance,
            cos(yaw) * horizontalDistance)
        // Orbit around the scene horizontally, while allowing independent vertical look
        // so the camera can aim above the horizon and inspect the sun/cloud lighting.
        let lookTarget = cameraTarget + SIMD3<Float>(0, tan(lookPitch) * distance, 0)
        let cameraView = Self.lookAt(
            eye: cameraEye,
            target: lookTarget,
            up: SIMD3<Float>(0, 1, 0))
        let cameraProjection = Self.perspective(
            fovY: 52 * .pi / 180, aspect: aspect, near: 0.1, far: 100)
        let cameraVP = cameraProjection * cameraView

        let lightPosition = lightDirection * 22
        let lightView = Self.lookAt(
            eye: lightPosition,
            target: SIMD3<Float>(0, 0, 0),
            up: SIMD3<Float>(0, 1, 0))
        let lightProjection = Self.orthographic(
            left: -13, right: 13, bottom: -13, top: 13, near: 0.1, far: 55)
        let lightVP = lightProjection * lightView

        let inverseViewProjection = simd_inverse(cameraVP)
        var skyUniforms = SkyUniforms(
            inverseViewProjection: inverseViewProjection,
            cameraPosition: SIMD4<Float>(cameraEye.x, cameraEye.y, cameraEye.z, 1),
            sunDirection: SIMD4<Float>(lightDirection.x, lightDirection.y, lightDirection.z, 0))

        let planeModel = matrix_identity_float4x4
        let pillarModel = Self.translation(SIMD3<Float>(0, 1.8, 0))

        let shadowPass = MTLRenderPassDescriptor()
        shadowPass.depthAttachment.texture = shadowTexture
        shadowPass.depthAttachment.loadAction = .clear
        shadowPass.depthAttachment.storeAction = .store
        shadowPass.depthAttachment.clearDepth = 1

        if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: shadowPass) {
            encoder.label = "Shadow map pass"
            encoder.setRenderPipelineState(shadowPipeline)
            encoder.setDepthStencilState(shadowDepthState)
            encoder.setFrontFacing(.counterClockwise)
            encoder.setCullMode(.back)
            encoder.setDepthBias(0.0015, slopeScale: 1.5, clamp: 0.01)
            encoder.setVertexBuffer(vertices, offset: 0, index: 0)

            var planeLightMVP = lightVP * planeModel
            encoder.setVertexBytes(&planeLightMVP, length: MemoryLayout<simd_float4x4>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)

            var pillarLightMVP = lightVP * pillarModel
            encoder.setVertexBytes(&pillarLightMVP, length: MemoryLayout<simd_float4x4>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 6, vertexCount: vertexCount - 6)
            encoder.endEncoding()
        }

        mainPass.colorAttachments[0].clearColor = MTLClearColor(red: 0.49, green: 0.68, blue: 0.82, alpha: 1)
        if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: mainPass) {
            encoder.label = "Sky and lit scene pass"
            if let skyPipeline, let skyDepthState {
                encoder.setRenderPipelineState(skyPipeline)
                encoder.setDepthStencilState(skyDepthState)
                encoder.setCullMode(.none)
                encoder.setFragmentBytes(&skyUniforms, length: MemoryLayout<SkyUniforms>.stride, index: 0)
                encoder.setFragmentTexture(cloudNoiseTexture, index: 0)
                encoder.setFragmentSamplerState(cloudNoiseSampler, index: 0)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }

            encoder.setRenderPipelineState(mainPipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setFrontFacing(.counterClockwise)
            encoder.setCullMode(.back)
            encoder.setVertexBuffer(vertices, offset: 0, index: 0)
            encoder.setFragmentTexture(shadowTexture, index: 0)
            encoder.setFragmentSamplerState(shadowSampler, index: 0)

            var planeUniforms = FrameUniforms(
                modelViewProjection: cameraVP * planeModel,
                model: planeModel,
                lightViewProjection: lightVP,
                lightDirection: SIMD4<Float>(lightDirection.x, lightDirection.y, lightDirection.z, 0),
                cameraPosition: SIMD4<Float>(cameraEye.x, cameraEye.y, cameraEye.z, 1))
            encoder.setVertexBytes(&planeUniforms, length: MemoryLayout<FrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&planeUniforms, length: MemoryLayout<FrameUniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)

            var pillarUniforms = FrameUniforms(
                modelViewProjection: cameraVP * pillarModel,
                model: pillarModel,
                lightViewProjection: lightVP,
                lightDirection: SIMD4<Float>(lightDirection.x, lightDirection.y, lightDirection.z, 0),
                cameraPosition: SIMD4<Float>(cameraEye.x, cameraEye.y, cameraEye.z, 1))
            encoder.setVertexBytes(&pillarUniforms, length: MemoryLayout<FrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&pillarUniforms, length: MemoryLayout<FrameUniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 6, vertexCount: vertexCount - 6)
            encoder.endEncoding()
        }

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    private static func vertexDescriptor() -> MTLVertexDescriptor {
        let descriptor = MTLVertexDescriptor()
        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = 0
        descriptor.attributes[0].bufferIndex = 0
        descriptor.attributes[1].format = .float3
        descriptor.attributes[1].offset = MemoryLayout<SIMD3<Float>>.stride
        descriptor.attributes[1].bufferIndex = 0
        descriptor.layouts[0].stride = MemoryLayout<Vertex>.stride
        return descriptor
    }

    private static func makeSceneVertices() -> [Vertex] {
        var result: [Vertex] = []
        func quad(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, normal: SIMD3<Float>) {
            result += [
                Vertex(position: a, normal: normal), Vertex(position: b, normal: normal), Vertex(position: c, normal: normal),
                Vertex(position: a, normal: normal), Vertex(position: c, normal: normal), Vertex(position: d, normal: normal)
            ]
        }

        let s: Float = 15
        quad(SIMD3(-s, 0, -s), SIMD3(-s, 0, s), SIMD3(s, 0, s), SIMD3(s, 0, -s), normal: SIMD3(0, 1, 0))

        let x: Float = 0.52
        let z: Float = 0.52
        let y0: Float = -1.8
        let y1: Float = 1.8
        let p000 = SIMD3<Float>(-x, y0, -z), p001 = SIMD3<Float>(-x, y0, z)
        let p010 = SIMD3<Float>(-x, y1, -z), p011 = SIMD3<Float>(-x, y1, z)
        let p100 = SIMD3<Float>(x, y0, -z), p101 = SIMD3<Float>(x, y0, z)
        let p110 = SIMD3<Float>(x, y1, -z), p111 = SIMD3<Float>(x, y1, z)
        quad(p001, p101, p111, p011, normal: SIMD3(0, 0, 1))
        quad(p100, p000, p010, p110, normal: SIMD3(0, 0, -1))
        quad(p000, p001, p011, p010, normal: SIMD3(-1, 0, 0))
        quad(p101, p100, p110, p111, normal: SIMD3(1, 0, 0))
        quad(p010, p011, p111, p110, normal: SIMD3(0, 1, 0))
        quad(p000, p100, p101, p001, normal: SIMD3(0, -1, 0))
        return result
    }

    private static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1)
        return m
    }

    private static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return simd_float4x4(columns: (
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        ))
    }

    private static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let y = 1 / tan(fovY * 0.5)
        let x = y / aspect
        return simd_float4x4(columns: (
            SIMD4<Float>(x, 0, 0, 0),
            SIMD4<Float>(0, y, 0, 0),
            SIMD4<Float>(0, 0, far / (near - far), -1),
            SIMD4<Float>(0, 0, (near * far) / (near - far), 0)
        ))
    }

    private static func orthographic(left: Float, right: Float, bottom: Float, top: Float, near: Float, far: Float) -> simd_float4x4 {
        return simd_float4x4(columns: (
            SIMD4<Float>(2 / (right - left), 0, 0, 0),
            SIMD4<Float>(0, 2 / (top - bottom), 0, 0),
            SIMD4<Float>(0, 0, 1 / (near - far), 0),
            SIMD4<Float>(-(right + left) / (right - left), -(top + bottom) / (top - bottom), near / (near - far), 1)
        ))
    }
}
