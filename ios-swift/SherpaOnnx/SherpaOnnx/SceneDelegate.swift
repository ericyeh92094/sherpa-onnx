//
//  SceneDelegate.swift
//  SherpaOnnx
//
//  Restructured to host the SecureTalk SwiftUI dashboard via UIHostingController
//  instead of loading Main.storyboard. The legacy `ViewController` /
//  `Main.storyboard` are still present as a reference for the simulate-streaming
//  algorithm, but they are no longer instantiated.
//

import SwiftUI
import UIKit

class SceneDelegate: UIResponder, UIWindowSceneDelegate {

    var window: UIWindow?
    private var currentFeature: SecureTalkFeature?

    func scene(_ scene: UIScene,
               willConnectTo session: UISceneSession,
               options connectionOptions: UIScene.ConnectionOptions) {
        guard let windowScene = scene as? UIWindowScene else { return }

        let initialFeature = SecureTalkFeature.feature(from: connectionOptions)
            ?? SecureTalkFeature.feature(from: session.stateRestorationActivity)

        installRootView(in: windowScene, initialFeature: initialFeature)
    }

    func stateRestorationActivity(for scene: UIScene) -> NSUserActivity? {
        SecureTalkFeature.makeSceneActivity(for: currentFeature)
    }

    func scene(_ scene: UIScene, continue userActivity: NSUserActivity) {
        guard let windowScene = scene as? UIWindowScene else { return }
        installRootView(in: windowScene,
                        initialFeature: SecureTalkFeature.feature(from: userActivity))
    }

    private func installRootView(in windowScene: UIWindowScene,
                                 initialFeature: SecureTalkFeature?) {
        currentFeature = initialFeature
        windowScene.userActivity = SecureTalkFeature.makeSceneActivity(for: initialFeature)

        let root = UIHostingController(
            rootView: SecureTalkRootView(initialFeature: initialFeature) { [weak self, weak windowScene] feature in
                self?.currentFeature = feature
                windowScene?.userActivity = SecureTalkFeature.makeSceneActivity(for: feature)
            }
        )
        let window = UIWindow(windowScene: windowScene)
        window.rootViewController = root
        window.makeKeyAndVisible()
        self.window = window
    }

    func sceneDidDisconnect(_ scene: UIScene) {}
    func sceneDidBecomeActive(_ scene: UIScene) {}
    func sceneWillResignActive(_ scene: UIScene) {}
    func sceneWillEnterForeground(_ scene: UIScene) {}
    func sceneDidEnterBackground(_ scene: UIScene) {}
}
