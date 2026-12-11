import SwiftUI

@main
struct NxtiveEngineApp: App {
    var body: some Scene {
        WindowGroup {
            MetalSceneView()
                .ignoresSafeArea()
                .statusBarHidden()
        }
    }
}
