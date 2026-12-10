class NormalizedText {
  const NormalizedText({required this.text, required this.hasLatin});

  final String text;
  final bool hasLatin;
}

class FeatureConfig {
  const FeatureConfig({
    required this.ngramMin,
    required this.ngramMax,
    required this.pad,
    required this.sublinearTf,
  });

  factory FeatureConfig.fromJson(Map<String, dynamic> json) {
    return FeatureConfig(
      ngramMin: (json['ngram_min'] as num).toInt(),
      ngramMax: (json['ngram_max'] as num).toInt(),
      pad: json['pad'] as String,
      sublinearTf: json['sublinear_tf'] as bool,
    );
  }

  final int ngramMin;
  final int ngramMax;
  final String pad;
  final bool sublinearTf;
}

class IntentConfig {
  const IntentConfig({
    required this.id,
    required this.status,
    required this.requiresConfirmation,
    required this.minScore,
    required this.minMargin,
    required this.slots,
  });

  factory IntentConfig.fromJson(Map<String, dynamic> json) {
    final rawSlots = (json['slots'] as List<dynamic>? ?? const <dynamic>[]);
    return IntentConfig(
      id: json['id'] as String,
      status: json['status'] as String,
      requiresConfirmation: json['requires_confirmation'] as bool,
      minScore: (json['min_score'] as num).toDouble(),
      minMargin: (json['min_margin'] as num).toDouble(),
      slots: rawSlots.map((dynamic e) => e as String).toList(growable: false),
    );
  }

  final String id;
  final String status;
  final bool requiresConfirmation;
  final double minScore;
  final double minMargin;
  final List<String> slots;
}

class ConfirmBandConfig {
  const ConfirmBandConfig({this.minScore, this.replyTemplate});

  factory ConfirmBandConfig.fromJson(Map<String, dynamic> json) {
    final score = json['min_score'];
    return ConfirmBandConfig(
      minScore: score == null ? null : (score as num).toDouble(),
      replyTemplate: json['reply_template'] as String?,
    );
  }

  final double? minScore;
  final String? replyTemplate;
}

class VoiceDecision {
  const VoiceDecision({
    required this.status,
    required this.reason,
    required this.intent,
    required this.score,
    required this.margin,
    required this.runnerUp,
    required this.slots,
    required this.text,
  });

  final String status;
  final String reason;
  final String intent;
  final double score;
  final double margin;
  final String runnerUp;
  final Map<String, String> slots;
  final String text;
}
