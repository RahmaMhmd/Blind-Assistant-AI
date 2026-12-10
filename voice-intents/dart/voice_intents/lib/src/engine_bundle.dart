import 'dart:typed_data';

import 'config_loader.dart';
import 'models.dart';
import 'normalizer.dart';
import 'scorer.dart';
import 'slots.dart';

class EngineBundle {
  const EngineBundle({
    required this.normalizer,
    required this.scorer,
    required this.intents,
    required this.slotExtractor,
    required this.replies,
    required this.confirmBand,
    required this.spokenNames,
  });

  final Normalizer normalizer;
  final TfidfScorer scorer;
  final Map<String, IntentConfig> intents;
  final SlotExtractor slotExtractor;
  final Map<String, Set<String>> replies;
  final ConfirmBandConfig confirmBand;
  final Map<String, String> spokenNames;
}

EngineBundle buildBundle(
  Map<String, dynamic> model, {
  Map<String, dynamic>? normalizerConfig,
  Map<String, dynamic>? commandsConfig,
  Map<String, dynamic>? slotsConfig,
  Map<String, dynamic>? repliesConfig,
  Map<String, dynamic>? spokenNamesConfig,
}) {
  final norm = Normalizer.fromJson(
    normalizerConfig ?? (model['normalizer'] as Map<String, dynamic>),
  );
  final intentList = commandsConfig != null
      ? parseCommandsConfig(commandsConfig)
      : (model['intents'] as List<dynamic>)
          .map((dynamic e) => IntentConfig.fromJson(e as Map<String, dynamic>))
          .toList(growable: false);
  final rawBand = (model['confirm_band'] as Map<String, dynamic>?) ?? const {};
  final rawSpoken = spokenNamesConfig ??
      (model['spoken_names'] as Map<String, dynamic>?) ??
      const {};
  return EngineBundle(
    normalizer: norm,
    scorer: TfidfScorer.fromModelJson(model),
    intents: <String, IntentConfig>{for (final i in intentList) i.id: i},
    slotExtractor: SlotExtractor.fromJson(
      slotsConfig ?? (model['slots'] as Map<String, dynamic>),
      norm,
    ),
    replies: parseReplySets(
      repliesConfig ?? (model['replies'] as Map<String, dynamic>),
      (String w) => norm.normalize(w).text,
    ),
    confirmBand: ConfirmBandConfig.fromJson(rawBand),
    spokenNames: parseStringMap(rawSpoken),
  );
}

EngineBundle buildBundleFromBytes(
  Uint8List modelBytes, {
  Uint8List? normalizerBytes,
  Uint8List? commandsBytes,
  Uint8List? slotsBytes,
  Uint8List? repliesBytes,
  Uint8List? spokenNamesBytes,
}) =>
    buildBundle(
      decodeJsonBytes(modelBytes),
      normalizerConfig: normalizerBytes == null ? null : decodeJsonBytes(normalizerBytes),
      commandsConfig: commandsBytes == null ? null : decodeJsonBytes(commandsBytes),
      slotsConfig: slotsBytes == null ? null : decodeJsonBytes(slotsBytes),
      repliesConfig: repliesBytes == null ? null : decodeJsonBytes(repliesBytes),
      spokenNamesConfig: spokenNamesBytes == null ? null : decodeJsonBytes(spokenNamesBytes),
    );

EngineBundle buildBundleFromFiles(
  String modelPath, {
  String? normalizerPath,
  String? commandsPath,
  String? slotsPath,
  String? repliesPath,
  String? spokenNamesPath,
}) =>
    buildBundle(
      decodeJsonFile(modelPath),
      normalizerConfig: normalizerPath == null ? null : decodeJsonFile(normalizerPath),
      commandsConfig: commandsPath == null ? null : decodeJsonFile(commandsPath),
      slotsConfig: slotsPath == null ? null : decodeJsonFile(slotsPath),
      repliesConfig: repliesPath == null ? null : decodeJsonFile(repliesPath),
      spokenNamesConfig: spokenNamesPath == null ? null : decodeJsonFile(spokenNamesPath),
    );
