# Native code in vad_plus_jni.cpp caches these classes and looks up their
# methods via JNI FindClass / GetMethodID / GetStaticMethodID in JNI_OnLoad.
-keep class dev.miracle.vad_plus.VadPlusHandleManager { *; }
-keep class dev.miracle.vad_plus.VADHandleInternal { *; }
-keep class dev.miracle.vad_plus.VADConfigInternal { *; }

# onnxruntime-android ships no consumer ProGuard rules; its JNI layer looks up
# ai.onnxruntime.* classes (such as OrtException) via FindClass and relies on
# OnnxTensor.buffer to keep backing DirectByteBuffers reachable from GC.
-keep class ai.onnxruntime.** { *; }
