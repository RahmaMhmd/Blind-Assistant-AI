import 'dart:typed_data';

import 'decision_policy.dart';
import 'engine_bundle.dart';
import 'models.dart';
import 'normalizer.dart';

class VoiceIntentEngine {
  VoiceIntentEngine(this._bundle);

  factory VoiceIntentEngine.fromJson(
    Map<String, dynamic> model, {
    Map<String, dynamic>? normalizerConfig,
    Map<String, dynamic>? commandsConfig,
    Map<String, dynamic>? slotsConfig,
    Map<String, dynamic>? repliesConfig,
    Map<String, dynamic>? spokenNamesConfig,
  }) =>
      VoiceIntentEngine(buildBundle(
        model,
        normalizerConfig: normalizerConfig,
        commandsConfig: commandsConfig,
        slotsConfig: slotsConfig,
        repliesConfig: repliesConfig,
        spokenNamesConfig: spokenNamesConfig,
      ));

  factory VoiceIntentEngine.fromBytes(
    Uint8List modelBytes, {
    Uint8List? normalizerBytes,
    Uint8List? commandsBytes,
    Uint8List? slotsBytes,
    Uint8List? repliesBytes,
    Uint8List? spokenNamesBytes,
  }) =>
      VoiceIntentEngine(buildBundleFromBytes(
        modelBytes,
        normalizerBytes: normalizerBytes,
        commandsBytes: commandsBytes,
        slotsBytes: slotsBytes,
        repliesBytes: repliesBytes,
        spokenNamesBytes: spokenNamesBytes,
      ));

  factory VoiceIntentEngine.fromFile(
    String modelPath, {
    String? normalizerPath,
    String? commandsPath,
    String? slotsPath,
    String? repliesPath,
    String? spokenNamesPath,
  }) =>
      VoiceIntentEngine(buildBundleFromFiles(
        modelPath,
        normalizerPath: normalizerPath,
        commandsPath: commandsPath,
        slotsPath: slotsPath,
        repliesPath: repliesPath,
        spokenNamesPath: spokenNamesPath,
      ));

  final EngineBundle _bundle;

  Normalizer get normalizer => _bundle.normalizer;

  Map<String, double> probabilities(String raw) =>
      _bundle.scorer.probabilities(_bundle.normalizer.normalize(raw).text);

  VoiceDecision decide(String raw) => evaluateDecision(_bundle, raw);

  String askConfirmReply(String intentId) {
    final name = _bundle.spokenNames[intentId] ?? intentId;
    return (_bundle.confirmBand.replyTemplate ?? '{command}')
        .replaceAll('{command}', name);
  }

  String? parseReply(String raw) {
    final text = _bundle.normalizer.normalize(raw).text;
    if (text.isEmpty) return null;
    final tokens = text.split(' ').toSet();
    final saidYes = tokens.any((_bundle.replies['yes'] ?? const {}).contains);
    final saidNo = tokens.any((_bundle.replies['no'] ?? const {}).contains);
    return saidYes == saidNo ? null : (saidYes ? 'yes' : 'no');
  }
}
