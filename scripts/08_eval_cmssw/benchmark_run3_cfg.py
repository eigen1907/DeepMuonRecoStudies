"""Compare ONNX preselection for Run-3 MuonIdProducer (muons1stStep) on Run-3 Data AOD or Run-3 MC RECO."""

import math
from pathlib import Path

import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
from Configuration.AlCa.GlobalTag import GlobalTag
from Configuration.Eras.Era_Run3_2024_cff import Run3_2024

options = VarParsing("analysis")
options.setDefault("maxEvents", 1000)
for name, default, kind, description in (
    ("mode", "baseline", VarParsing.varType.string, "Benchmark case (baseline|cpu_nonfilter|cpu_filter|gpu_nonfilter|gpu_filter)"),
    ("threshold", 0.5, VarParsing.varType.float, "Probability cut"),
    ("modelPath", str(Path(__file__).resolve().parents[2] / "output/07_onnx/run3-mc/lca/model.onnx"),
     VarParsing.varType.string, "ONNX model path"),
    ("useOuterState", 0, VarParsing.varType.int, "1 to feed outer track state (Propagator models), 0 for inner state"),
    ("isData", 0, VarParsing.varType.int, "1 for Run-3 Data (AOD), 0 for Run-3 MC (RECO)"),
    ("globalTag", "", VarParsing.varType.string, "Optional GlobalTag override"),
    ("skipEvents", 0, VarParsing.varType.int, "Number of input events to skip before processing"),
    ("validationOutput", "", VarParsing.varType.string, "Optional EDM validation file"),
):
    options.register(name, default, VarParsing.multiplicity.singleton, kind, description)
options.parseArguments()

if options.mode not in ("baseline", "cpu_nonfilter", "cpu_filter", "gpu_nonfilter", "gpu_filter"):
    raise ValueError("Unknown benchmark mode: " + options.mode)
if not math.isfinite(options.threshold) or not 0 <= options.threshold <= 1:
    raise ValueError("threshold must be a probability between 0 and 1")
if options.skipEvents < 0:
    raise ValueError("skipEvents must be non-negative")
if not options.inputFiles and options.maxEvents != 0:
    raise ValueError("Pass inputFiles=file:/path/to/run3-input.root")

is_data = bool(options.isData)
gt = options.globalTag or ("140X_dataRun3_v20" if is_data else "140X_mcRun3_2024_realistic_v26")

process = cms.Process("MUONBENCH", Run3_2024)
if is_data:
    # Full official CMS Run-3 2024 Data reconstruction from RAW (identical methodology to Phase-2).
    for configuration in (
        "Configuration.StandardSequences.Services_cff",
        "SimGeneral.HepPDTESSource.pythiapdt_cfi",
        "FWCore.MessageService.MessageLogger_cfi",
        "Configuration.EventContent.EventContent_cff",
        "Configuration.StandardSequences.GeometryRecoDB_cff",
        "Configuration.StandardSequences.MagneticField_cff",
        "Configuration.StandardSequences.RawToDigi_Data_cff",
        "Configuration.StandardSequences.L1Reco_cff",
        "Configuration.StandardSequences.Reconstruction_Data_cff",
        "Configuration.StandardSequences.FrontierConditions_GlobalTag_cff",
    ):
        process.load(configuration)
else:
    for configuration in (
        "Configuration.StandardSequences.Services_cff",
        "FWCore.MessageService.MessageLogger_cfi",
        "Configuration.StandardSequences.GeometryRecoDB_cff",
        "Configuration.StandardSequences.MagneticField_cff",
        "Configuration.StandardSequences.FrontierConditions_GlobalTag_cff",
        "TrackPropagation.SteppingHelixPropagator.SteppingHelixPropagatorAny_cfi",
        "TrackPropagation.SteppingHelixPropagator.SteppingHelixPropagatorAlong_cfi",
        "TrackPropagation.SteppingHelixPropagator.SteppingHelixPropagatorOpposite_cfi",
        "TrackingTools.TrackAssociator.DetIdAssociatorESProducer_cff",
        "RecoMuon.DetLayers.muonDetLayerGeometry_cfi",
        "RecoMuon.MuonIdentification.muons1stStep_cfi",
    ):
        process.load(configuration)

process.GlobalTag = GlobalTag(process.GlobalTag, gt, "")
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(options.maxEvents))
process.source = (
    cms.Source(
        "PoolSource",
        fileNames=cms.untracked.vstring(options.inputFiles),
        skipEvents=cms.untracked.uint32(options.skipEvents),
    )
    if options.inputFiles else cms.Source("EmptySource")
)
process.options = cms.untracked.PSet(
    numberOfThreads=cms.untracked.uint32(4),
    numberOfStreams=cms.untracked.uint32(1),
    accelerators=cms.untracked.vstring("cpu"),
    wantSummary=cms.untracked.bool(False),
)

if is_data:
    process.raw2digi_step = cms.Path(process.RawToDigi)
    process.L1Reco_step = cms.Path(process.L1Reco)
    process.reconstruction_step = cms.Path(process.reconstruction)
    if options.mode != "baseline":
        from RecoMuon.MuonIdentification.muonIdONNX_cff import customizeMuonIdONNX

        process = customizeMuonIdONNX(
            process,
            str(Path(options.modelPath).resolve()),
            backend="cuda" if options.mode.startswith("gpu_") else "cpu",
            applyFilter=options.mode.endswith("_filter"),
            threshold=options.threshold,
            useOuterState=bool(options.useOuterState),
        )
    process.recoProducts = cms.OutputModule(
        "AsciiOutputModule",
        verbosity=cms.untracked.uint32(0),
        outputCommands=process.RECOEventContent.outputCommands,
    )
    process.consumeRECO = cms.EndPath(process.recoProducts, process.reconstructionTask)
    from FWCore.Modules.logErrorHarvester_cff import customiseLogErrorHarvesterUsingOutputCommands
    process = customiseLogErrorHarvesterUsingOutputCommands(process)
    from Configuration.StandardSequences.earlyDeleteSettings_cff import customiseEarlyDelete
    process = customiseEarlyDelete(process)
else:
    # Re-run MuonIdProducer (SteppingHelixPropagator + DT/CSC/RPC/GEM segment matching & arbitration)
    # directly from stored generalTracks + TrackExtra and muon segments on Run-3 MC RECO.
    process.muons1stStep.fillEnergy = cms.bool(False)
    process.muons1stStep.fillCaloCompatibility = cms.bool(False)
    process.muons1stStep.fillIsolation = cms.bool(False)
    process.muons1stStep.writeIsoDeposits = cms.bool(False)
    process.muons1stStep.fillShowerDigis = cms.bool(False)
    process.muons1stStep.fillTrackerKink = cms.bool(False)
    process.muons1stStep.fillGlobalTrackQuality = cms.bool(False)
    process.muons1stStep.fillGlobalTrackRefits = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.useEcal = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.useHcal = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.useHO = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.useCalo = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.usePreshower = cms.bool(False)
    process.muons1stStep.TrackAssociatorParameters.useMuon = cms.bool(True)
    process.muons1stStep.TrackAssociatorParameters.useGEM = cms.bool(True)
    process.muons1stStep.inputCollectionTypes = cms.vstring("inner tracks")
    process.muons1stStep.inputCollectionLabels = cms.VInputTag(cms.InputTag("generalTracks"))

    process.muonIdProducerTask = cms.Task(process.muons1stStep)
    if options.mode != "baseline":
        from RecoMuon.MuonIdentification.muonIdONNX_cff import customizeMuonIdONNX

        process = customizeMuonIdONNX(
            process,
            str(Path(options.modelPath).resolve()),
            backend="cuda" if options.mode.startswith("gpu_") else "cpu",
            applyFilter=options.mode.endswith("_filter"),
            threshold=options.threshold,
            useOuterState=bool(options.useOuterState),
        )

    process.muonId_step = cms.Path(process.muonIdProducerTask)
    keep_cmds = ["drop *", "keep *_muons1stStep_*_MUONBENCH"]
    if options.mode != "baseline":
        keep_cmds.append("keep *_muonIdONNX_*_MUONBENCH")
    process.recoProducts = cms.OutputModule(
        "AsciiOutputModule",
        verbosity=cms.untracked.uint32(0),
        outputCommands=cms.untracked.vstring(*keep_cmds),
    )
    process.consumeRECO = cms.EndPath(process.recoProducts)

process.MessageLogger.cerr.FwkReport.reportEvery = 1
process.MessageLogger.cerr.FwkReport.limit = cms.untracked.int32(-1)
process.MessageLogger.cerr.DeepMuonReco = cms.untracked.PSet(limit=cms.untracked.int32(-1))
process.MessageLogger.cerr.FastReport = cms.untracked.PSet(limit=cms.untracked.int32(-1))
process.load("HLTrigger.Timer.FastTimerService_cfi")
process.FastTimerService.printEventSummary = True
process.FastTimerService.printJobSummary = True
process.FastTimerService.writeJSONSummary = True
process.FastTimerService.jsonFileName = "resources.json"
process.FastTimerService.enableDQM = False

if options.validationOutput:
    process.validation = cms.OutputModule(
        "PoolOutputModule",
        fileName=cms.untracked.string(options.validationOutput),
        outputCommands=cms.untracked.vstring(
            "drop *",
            "keep *_muons1stStep_*_MUONBENCH",
            "keep *_muonIdONNX_*_MUONBENCH",
            "keep *_generalTracks_*_*",
            "keep *_dt4DSegments_*_*",
            "keep *_cscSegments_*_*",
            "keep *_gemSegments_*_*",
        ),
    )
    process.writeValidation = cms.EndPath(process.validation)
