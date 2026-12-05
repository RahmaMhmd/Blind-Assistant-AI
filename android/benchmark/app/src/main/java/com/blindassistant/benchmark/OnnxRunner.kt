package com.blindassistant.benchmark

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer

object OnnxRunner {
    private fun findModel(context: Context, fileName: String): File? {
        val extFile = File(context.getExternalFilesDir(null), fileName)
        if (extFile.isFile) return extFile
        val cacheFile = File(context.cacheDir, fileName)
        val assetList = context.assets.list("")?.toSet().orEmpty()
        if (fileName !in assetList) return null
        context.assets.open(fileName).use { input ->
            cacheFile.outputStream().use { output -> input.copyTo(output) }
        }
        return cacheFile
    }

    fun availableCount(context: Context, specs: List<OnnxModelSpec>): Int {
        return specs.count { findModel(context, it.file) != null }
    }

    fun run(
        context: Context,
        spec: OnnxModelSpec,
        warmup: Int,
        timed: Int,
        delegate: String = "cpu",
        repetitions: Int = 1
    ): ModelBenchmarkResult {
        val modelFile = findModel(context, spec.file)
            ?: return ModelBenchmarkResult(spec.name, "missing_model", delegate = delegate, detail = "copy ${spec.file} to app files dir")
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        when (delegate.lowercase()) {
            "cpu" -> {}
            "nnapi" -> {
                try {
                    opts.addNnapi()
                } catch (err: Exception) {
                    return ModelBenchmarkResult(spec.name, "unsupported_delegate", delegate = delegate, detail = err.message ?: "NNAPI unavailable")
                }
            }
            "gpu" -> {
                return ModelBenchmarkResult(
                    spec.name,
                    "unsupported_delegate",
                    delegate = delegate,
                    detail = "ORT Android AAR ships CPU/XNNPACK + NNAPI; GPU delegate requires QNN/OpenGL EP or LiteRT GPU"
                )
            }
            else -> return ModelBenchmarkResult(spec.name, "unsupported_delegate", delegate = delegate, detail = "unknown delegate $delegate")
        }

        val shape = spec.inputShape.toLongArray()
        val elemCount = shape.fold(1L) { acc, d -> acc * d }.toInt()
        val floats = FloatArray(elemCount) { 0.5f }

        return try {
            env.createSession(modelFile.absolutePath, opts).use { session ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape).use { tensor ->
                    val feed = mapOf(spec.inputName to tensor)
                    BenchmarkHarness.measureRepeated(repetitions) {
                        BenchmarkHarness.measure(context, spec.name, warmup, timed, delegate = delegate) {
                            session.run(feed).close()
                        }
                    }
                }
            }
        } catch (err: Exception) {
            ModelBenchmarkResult(spec.name, "error", delegate = delegate, detail = err.message ?: "onnx failed")
        }
    }

    fun runSustainedLoop(
        context: Context,
        spec: OnnxModelSpec,
        durationSeconds: Int,
        sampleIntervalSeconds: Int,
        delegate: String = "cpu"
    ): List<SustainedSample> {
        val modelFile = findModel(context, spec.file) ?: return emptyList()
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        if (delegate.lowercase() == "nnapi") opts.addNnapi()
        val shape = spec.inputShape.toLongArray()
        val elemCount = shape.fold(1L) { acc, d -> acc * d }.toInt()
        val floats = FloatArray(elemCount) { 0.5f }
        val trace = mutableListOf<SustainedSample>()

        env.createSession(modelFile.absolutePath, opts).use { session ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape).use { tensor ->
                val feed = mapOf(spec.inputName to tensor)
                val startNs = System.nanoTime()
                var nextBucket = sampleIntervalSeconds
                val window = mutableListOf<Double>()
                while (true) {
                    val t0 = System.nanoTime()
                    session.run(feed).close()
                    window.add((System.nanoTime() - t0) / 1_000_000.0)
                    val elapsedSec = ((System.nanoTime() - startNs) / 1_000_000_000L).toInt()
                    if (elapsedSec >= nextBucket && window.isNotEmpty()) {
                        val snap = DeviceMetrics.capture(context)
                        val stats = StatsCalculator.summarize(window)
                        trace.add(
                            SustainedSample(
                                elapsedSec = elapsedSec,
                                tempC = snap.tempC,
                                thermalStatus = snap.thermalStatus,
                                batteryPct = snap.batteryPct,
                                p50Ms = stats.medianMs,
                                p95Ms = stats.p95Ms
                            )
                        )
                        window.clear()
                        nextBucket += sampleIntervalSeconds
                    }
                    if (elapsedSec >= durationSeconds) break
                }
            }
        }
        return trace
    }
}
