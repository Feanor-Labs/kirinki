# Keep Kirinki JNI entry points, DTOs, exceptions, and native callbacks invoked from libkirinki_jni.so
-keep class ai.feanorlabs.kirinki.KirinkiNativeBridge {
    native <methods>;
}
-keep interface ai.feanorlabs.kirinki.KirinkiLanguageIdentifier {
    public ai.feanorlabs.kirinki.Core12Language identify(java.lang.String);
}
-keep class ai.feanorlabs.kirinki.Core12Language {
    public java.lang.String getCode();
}
-keep class ai.feanorlabs.kirinki.NativeTranscriptionResult { *; }
-keep class ai.feanorlabs.kirinki.NativeEditResult { *; }
-keep class ai.feanorlabs.kirinki.KirinkiIsaInfo { *; }
-keep class ai.feanorlabs.kirinki.KirinkiException {
    public <init>(int, java.lang.String);
}
-keep class ai.feanorlabs.kirinki.KirinkiLoadException {
    public <init>(int, java.lang.String);
}
-keep class ai.feanorlabs.kirinki.KirinkiInferenceException {
    public <init>(int, java.lang.String);
}

