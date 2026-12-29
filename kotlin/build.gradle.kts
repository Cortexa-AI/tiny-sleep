// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

plugins {
    kotlin("jvm") version "2.4.21"
}

group = "ai.cortexa"
version = "0.1.0"

repositories {
    mavenCentral()
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

kotlin {
    jvmToolchain(21)
}
