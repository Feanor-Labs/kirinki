plugins {
    id("com.android.library") version "8.13.0"
    id("org.jetbrains.kotlin.android") version "2.0.21"
    id("maven-publish")
    id("signing")
}

group = "ai.feanorlabs"
version = "0.3.0"

android {
    namespace = "ai.feanorlabs.kirinki"
    compileSdk = 36

    defaultConfig {
        minSdk = 24

        consumerProguardFiles("consumer-rules.pro")

        ndk {
            // Production Android phones are arm64-v8a; x86_64 supports Android Studio emulators.
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20", "-O3", "-fvisibility=hidden")
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DKIRINKI_BUILD_TESTS=OFF",
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
            withJavadocJar()
        }
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = "ai.feanorlabs"
            artifactId = "kirinki-android"
            version = project.version.toString()

            afterEvaluate {
                from(components["release"])
            }

            pom {
                name.set("Kirinki Android SDK")
                description.set(
                    "On-device speech recognition and dictation cleanup SDK for Android " +
                        "(Kirinki-Global 12-language ASR and Kirinki-110M + Kirinki-Edit-14M English stack).",
                )
                url.set("https://github.com/Feanor-Labs/kirinki")
                licenses {
                    license {
                        name.set("Apache License, Version 2.0")
                        url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                    }
                }
                developers {
                    developer {
                        id.set("maxgrev")
                        name.set("Max Grev")
                        organization.set("Feanor Labs")
                        organizationUrl.set("https://feanorlabs.com")
                    }
                }
                scm {
                    connection.set("scm:git:git://github.com/Feanor-Labs/kirinki.git")
                    developerConnection.set("scm:git:ssh://github.com:Feanor-Labs/kirinki.git")
                    url.set("https://github.com/Feanor-Labs/kirinki")
                }
            }
        }
    }

    repositories {
        maven {
            name = "Staging"
            url = uri(layout.buildDirectory.dir("staging-deploy"))
        }
    }
}

signing {
    val signingKey = providers.gradleProperty("signingInMemoryKey").orNull
    val signingPassword = providers.gradleProperty("signingInMemoryKeyPassword").orNull
    isRequired = !signingKey.isNullOrBlank()
    if (!signingKey.isNullOrBlank()) {
        useInMemoryPgpKeys(signingKey, signingPassword ?: "")
        sign(publishing.publications["release"])
    }
}
