import 'engine_bundle.dart';
import 'models.dart';

const VoiceDecision emptyDecision = VoiceDecision(
  status: 'repeat',
  reason: 'empty',
  intent: '',
  score: 0.0,
  margin: 0.0,
  runnerUp: '',
  slots: <String, String>{},
  text: '',
);

(String, double, String, double) findTopTwo(Map<String, double> probs) {
  var topId = '';
  var topScore = -1.0;
  var secondId = '';
  var secondScore = -1.0;
  for (final entry in probs.entries) {
    if (entry.value > topScore) {
      secondId = topId;
      secondScore = topScore;
      topId = entry.key;
      topScore = entry.value;
    } else if (entry.value > secondScore) {
      secondId = entry.key;
      secondScore = entry.value;
    }
  }
  return (topId, topScore, secondId, secondScore);
}

(String, String) resolveStatus({
  required IntentConfig intent,
  required double score,
  required double margin,
  required bool hasLatin,
  required ConfirmBandConfig confirmBand,
}) {
  if (hasLatin) return ('repeat', 'latin');
  final lowScore = score < intent.minScore;
  final smallMargin = margin < intent.minMargin;
  if (lowScore || smallMargin) {
    final reason = lowScore ? 'low_score' : 'small_margin';
    final band = confirmBand.minScore;
    if (band != null && intent.status != 'out_of_scope' && score >= band) {
      return ('ask_confirm', reason);
    }
    return ('repeat', reason);
  }
  if (intent.status == 'out_of_scope') return ('not_a_command', '');
  if (intent.status == 'not_available_yet') return ('unavailable', '');
  return (intent.requiresConfirmation ? 'confirm' : 'run', '');
}

VoiceDecision evaluateDecision(EngineBundle bundle, String raw) {
  final norm = bundle.normalizer.normalize(raw);
  if (norm.text.isEmpty) return emptyDecision;
  final (topId, topScore, secondId, secondScore) =
      findTopTwo(bundle.scorer.probabilities(norm.text));
  final intent = bundle.intents[topId]!;
  final margin = topScore - secondScore;
  final (status, reason) = resolveStatus(
    intent: intent,
    score: topScore,
    margin: margin,
    hasLatin: norm.hasLatin,
    confirmBand: bundle.confirmBand,
  );
  return VoiceDecision(
    status: status,
    reason: reason,
    intent: topId,
    score: topScore,
    margin: margin,
    runnerUp: secondId,
    slots: bundle.slotExtractor.extract(norm.text, intent.slots),
    text: norm.text,
  );
}
