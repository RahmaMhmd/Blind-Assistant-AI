package com.blindassistant.benchmark

import android.content.Context
import org.json.JSONObject

data class OnnxModelSpec(
    val name: String,
    val file: String,
    val inputName: String,
    val inputSize: Int,
    val inputShape: List<Long> = listOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
)

data class TfLiteModelSpec(
    val name: String,
    val file: String
)

data class SherpaKwsModelSpec(
    val name: String,
    val encoderFile: String,
    val decoderFile: String,
    val joinerFile: String,
    val tokensFile: String,
    val keywordsFile: String
)

data class SustainedConfig(
    val enabled: Boolean = false,
    val modelName: String = "dfine_small_int8",
    val durationSeconds: Int = 300,
    val sampleIntervalSeconds: Int = 10
)

data class BenchmarkConfig(
    val warmupRuns: Int,
    val timedRuns: Int,
    val repetitions: Int,
    val minBatteryPct: Int,
    val delegates: List<String>,
    val sustainedMode: SustainedConfig,
    val reportFile: String,
    val onnxModels: List<OnnxModelSpec>,
    val tfliteModels: List<TfLiteModelSpec>,
    val sherpaKwsModels: List<SherpaKwsModelSpec>,
    val barcodeWidth: Int,
    val barcodeHeight: Int
)

object ConfigLoader {
    fun load(context: Context): BenchmarkConfig {
        val raw = context.assets.open("benchmark_config.json").bufferedReader().use { it.readText() }
        val root = JSONObject(raw)
        val arr = root.getJSONArray("onnxModels")
        val models = (0 until arr.length()).map { idx ->
            val obj = arr.getJSONObject(idx)
            val inputSize = obj.getInt("inputSize")
            val shapeArr = obj.optJSONArray("inputShape")
            val shape = if (shapeArr != null && shapeArr.length() > 0) {
                (0 until shapeArr.length()).map { shapeArr.getLong(it) }
            } else {
                listOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
            }
            OnnxModelSpec(
                name = obj.getString("name"),
                file = obj.getString("file"),
                inputName = obj.getString("inputName"),
                inputSize = inputSize,
                inputShape = shape
            )
        }
        val tflArr = root.optJSONArray("tfliteModels")
        val tfliteModels = if (tflArr == null) emptyList() else (0 until tflArr.length()).map { idx ->
            val obj = tflArr.getJSONObject(idx)
            TfLiteModelSpec(name = obj.getString("name"), file = obj.getString("file"))
        }
        val kwsArr = root.optJSONArray("sherpaKwsModels")
        val kwsModels = if (kwsArr == null) emptyList() else (0 until kwsArr.length()).map { idx ->
            val obj = kwsArr.getJSONObject(idx)
            SherpaKwsModelSpec(
                name = obj.getString("name"),
                encoderFile = obj.getString("encoderFile"),
                decoderFile = obj.getString("decoderFile"),
                joinerFile = obj.getString("joinerFile"),
                tokensFile = obj.getString("tokensFile"),
                keywordsFile = obj.getString("keywordsFile")
            )
        }
        val delArr = root.optJSONArray("delegates")
        val delegates = if (delArr == null || delArr.length() == 0) {
            listOf("cpu")
        } else {
            (0 until delArr.length()).map { delArr.getString(it) }
        }
        val susObj = root.optJSONObject("sustainedMode")
        val sustained = if (susObj == null) {
            SustainedConfig()
        } else {
            SustainedConfig(
                enabled = susObj.optBoolean("enabled", false),
                modelName = susObj.optString("modelName", "dfine_small_int8"),
                durationSeconds = susObj.optInt("durationSeconds", 300),
                sampleIntervalSeconds = susObj.optInt("sampleIntervalSeconds", 10)
            )
        }
        return BenchmarkConfig(
            warmupRuns = root.getInt("warmupRuns"),
            timedRuns = root.getInt("timedRuns"),
            repetitions = root.optInt("repetitions", 3),
            minBatteryPct = root.optInt("minBatteryPct", 50),
            delegates = delegates,
            sustainedMode = sustained,
            reportFile = root.getString("reportFile"),
            onnxModels = models,
            tfliteModels = tfliteModels,
            sherpaKwsModels = kwsModels,
            barcodeWidth = root.getInt("barcodeWidth"),
            barcodeHeight = root.getInt("barcodeHeight")
        )
    }
}
