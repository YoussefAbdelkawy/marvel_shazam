import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.yusef.marvelshazam"
    compileSdk {
        version = release(36)
    }

    defaultConfig {
        applicationId = "com.yusef.marvelshazam"
        minSdk = 28
        targetSdk = 36
        versionCode = 2
        versionName = "1.0.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        externalNativeBuild {
            cmake {
                cppFlags += "-std=c++17"
            }
        }
    }

    // Release signing: android/keystore.properties (git-ignored) -> storeFile, storePassword, keyAlias, keyPassword
    val ks = rootProject.file("keystore.properties")
    signingConfigs {
        if (ks.exists()) create("release") {
            val p = Properties().apply { ks.inputStream().use { load(it) } }
            storeFile = rootProject.file(p.getProperty("storeFile"))
            storePassword = p.getProperty("storePassword")
            keyAlias = p.getProperty("keyAlias")
            keyPassword = p.getProperty("keyPassword")
        }
    }

    buildTypes {
        debug {
            ndk { abiFilters += listOf("arm64-v8a", "x86_64") }   // x86_64: emulator only
        }
        release {
            isMinifyEnabled = true
            signingConfigs.findByName("release")?.let { signingConfig = it }
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            ndk {
                abiFilters += listOf("arm64-v8a")
                if (project.hasProperty("withX86")) abiFilters += listOf("x86_64")   // -PwithX86: test the release build on the emulator
            }
        }
        create("parity") {                                         // debug + golden files + device tests
            initWith(getByName("debug"))
            matchingFallbacks += listOf("debug")
        }
    }
    testBuildType = "parity"

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = libs.versions.cmake.get()
        }
    }

    // Large index/model files are memory-mapped straight from the APK, so they must not be compressed.
    androidResources {
        noCompress += listOf("i8", "i32", "bin", "f32", "u32", "onnx")
        // dev-only, never in the APK: the unquantised embedder, and the subtitle text (copyrighted;
        // the phone uses hashed word pairs instead, see tools/export_bigrams.py)
        ignoreAssetsPatterns += listOf("!model.fp32.onnx", "!text.bin", "!text_index.bin")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(libs.androidx.webkit)
    implementation(libs.onnxruntime.android)
    testImplementation(libs.junit)
    testImplementation(libs.json)          // real org.json: android.jar only has stubs
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.test.runner)
}

// The UI is the desktop page (app/static); copy it in so both apps always show the same thing.
val copyWebUi by tasks.registering(Sync::class) {
    from(rootProject.file("../app/static"))
    into(file("src/main/assets/web"))
}
tasks.named("preBuild") { dependsOn(copyWebUi) }
