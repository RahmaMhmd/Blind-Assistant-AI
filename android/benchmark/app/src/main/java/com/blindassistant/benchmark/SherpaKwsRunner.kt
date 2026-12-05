package com.blindassistant.benchmark

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer

/**
 * Benchmarks Sherpa-ONNX Zipformer keyword-spotter encoder latency when pushed to device files.
 * Full streaming keyword decoding requires adding the sherpa-onnx Android AAR.
 */
object SherpaKwsRunner {
    private fun findFile(context: Context, fileName: String): File? {
        val extFile = File(context.getExternalFilesDir(null), fileName)
        if (extFile.isFile) return extFile
        val assetList = context.assets.list("")?.toSet().orEmpty()
        if (fileName !in assetList) return null
        val cacheFile = File(context.cacheDir, fileName)
        context.assets.open(fileName).use { input ->
            cacheFile.outputStream().use { output -> input.copyTo(output) }
        }
        return cacheFile
    }

    fun run(
        context: Context,
        spec: SherpaKwsModelSpec,
        warmup: Int,
        timed: Int,
        repetitions: Int = 1
    ): ModelBenchmarkResult {
        val encoder = findFile(context, spec.encoderFile)
            ?: return ModelBenchmarkResult(
                spec.name,
                "missing_model",
                delegate = "cpu",
                detail = "push ${spec.encoderFile} (and decoder/joiner/tokens/keywords) or attach sherpa-onnx AAR"
            )
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
        // Standard Zipformer encoder input: [batch=1, frames=45, mel_bins=80]
        val shape = longArrayOf(1L, 45L, 80L)
        val floats = FloatArray(1 * 45 * 80) { 0.1f }
        return try {
            env.createSession(encoder.absolutePath, opts).use { session ->
                val inName = session.inputNames.firstOrNull() ?: "x"
                OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape).use { tensor ->
                    val feed = mapOf(inName to tensor)
                    BenchmarkHarness.measureRepeated(repetitions) {
                        BenchmarkHarness.measure(context, spec.name, warmup, timed, delegate = "cpu") {
                            session.run(feed).close()
                        }
                    }
                }
            }
        } catch (err: Exception) {
            ModelBenchmarkResult(spec.name, "error", delegate = "cpu", detail = err.message ?: "kws encoder failed")
        }
    }
}
