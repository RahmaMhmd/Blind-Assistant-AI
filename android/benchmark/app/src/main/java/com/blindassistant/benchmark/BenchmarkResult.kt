package com.blindassistant.benchmark

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

data class SustainedSample(
    val elapsedSec: Int,
    val tempC: Double,
    val thermalStatus: Int,
    val batteryPct: Int,
    val p50Ms: Double,
    val p95Ms: Double
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("elapsedSec", elapsedSec)
        put("tempC", tempC)
        put("thermalStatus", thermalStatus)
        put("batteryPct", batteryPct)
        put("p50Ms", p50Ms)
        put("p95Ms", p95Ms)
    }
}

data class ModelBenchmarkResult(
    val name: String,
    val status: String,
    val delegate: String = "cpu",
    val stats: LatencyStats? = null,
    val repeatStats: RepeatStats? = null,
    val memDeltaMb: Double = 0.0,
    val tempBeforeC: Double = 0.0,
    val tempAfterC: Double = 0.0,
    val correctRate: Double? = null,
    val wrongRate: Double? = null,
    val total: Int = 0,
    val correct: Int = 0,
    val detail: String = ""
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("name", name)
        put("status", status)
        put("delegate", delegate)
        put("memDeltaMb", memDeltaMb)
        put("tempBeforeC", tempBeforeC)
        put("tempAfterC", tempAfterC)
        put("detail", detail)
        if (correctRate != null) {
            put("correctRate", correctRate)
            put("wrongRate", wrongRate ?: 0.0)
            put("total", total)
            put("correct", correct)
        }
        if (stats != null) {
            put("meanMs", stats.meanMs)
            put("medianMs", stats.medianMs)
            put("p95Ms", stats.p95Ms)
            put("minMs", stats.minMs)
            put("maxMs", stats.maxMs)
        }
        if (repeatStats != null) {
            put("repeatMedianMs", repeatStats.medianOfMediansMs)
            put("repeatSpreadMs", repeatStats.spreadMs)
            put("runMediansMs", JSONArray(repeatStats.runMediansMs))
        }
    }
}

object BenchmarkHarness {
    const val MEASUREMENT_DEFINITION =
        "Warmup runs excluded; per-step start=pre-allocated input tensor ready before session.run()/interp.run(), end=inference call return before result discard (excludes disk I/O and session init). ML Kit includes InputImage.fromBitmap + Tasks.await(process)."

    fun measure(
        context: Context,
        name: String,
        warmup: Int,
        timed: Int,
        delegate: String = "cpu",
        step: () -> Unit
    ): ModelBenchmarkResult {
        val before = DeviceMetrics.capture(context)
        repeat(warmup) { step() }
        val times = (1..timed).map {
            val t0 = System.nanoTime()
            step()
            (System.nanoTime() - t0) / 1_000_000.0
        }
        val after = DeviceMetrics.capture(context)
        val delta = ((after.nativeHeapMb - before.nativeHeapMb) * 100.0).toLong() / 100.0
        return ModelBenchmarkResult(
            name = name,
            status = "ok",
            delegate = delegate,
            stats = StatsCalculator.summarize(times),
            memDeltaMb = delta,
            tempBeforeC = before.tempC,
            tempAfterC = after.tempC
        )
    }

    fun measureRepeated(
        repetitions: Int,
        runOnce: () -> ModelBenchmarkResult
    ): ModelBenchmarkResult {
        val count = repetitions.coerceAtLeast(1)
        val runs = mutableListOf<ModelBenchmarkResult>()
        for (i in 0 until count) {
            val r = runOnce()
            if (r.status != "ok" || r.stats == null) {
                return r
            }
            runs.add(r)
        }
        val repStats = StatsCalculator.summarizeRepeats(runs.map { it.stats!!.medianMs })
        val medianIdx = runs.indices.minByOrNull { kotlin.math.abs(runs[it].stats!!.medianMs - repStats.medianOfMediansMs) } ?: 0
        val chosen = runs[medianIdx]
        return chosen.copy(
            repeatStats = repStats,
            tempBeforeC = runs.first().tempBeforeC,
            tempAfterC = runs.last().tempAfterC,
            detail = if (chosen.detail.isEmpty()) "runs=$count" else "${chosen.detail};runs=$count"
        )
    }
}
