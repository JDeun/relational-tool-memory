"""Matched fictional release notices for the training and calibration tools."""

TRAIN = (
    (
        "We upgraded the producer and kept the consumer on its previous release.",
        "We upgraded the consumer and kept the producer on its previous release.",
    ),
    (
        "The sink stayed on the same build while the source received a patch.",
        "The source stayed on the same build while the sink received a patch.",
    ),
    (
        "The sender changed in this release and the receiver stayed the same.",
        "The sender stayed the same in this release and the receiver changed.",
    ),
    (
        "The receiver did not change during the rollout of the new sender.",
        "The sender did not change during the rollout of the new receiver.",
    ),
    (
        "We replaced the writer and left the reader untouched.",
        "We replaced the reader and left the writer untouched.",
    ),
    (
        "The subscriber kept its old configuration while we reconfigured the publisher.",
        "We reconfigured the subscriber while the publisher kept its old configuration.",
    ),
    (
        "The source now runs the revised code and the sink still runs the original code.",
        "The source still runs the original code and the sink now runs the revised code.",
    ),
    (
        "No changes went into the consumer during this producer update.",
        "During this consumer update no changes went into the producer.",
    ),
    (
        "The team deployed a new exporter alongside the existing importer.",
        "The team deployed a new importer alongside the existing exporter.",
    ),
    (
        "We retained the existing reader when we switched to the revised writer.",
        "We retained the existing writer when we switched to the revised reader.",
    ),
    (
        "This patch modifies the publisher and leaves the subscriber untouched.",
        "This patch leaves the publisher untouched and modifies the subscriber.",
    ),
    (
        "The consumer remained unchanged as the producer moved to a newer build.",
        "The consumer moved to a newer build as the producer remained unchanged.",
    ),
    (
        "The sender now uses a new implementation and the receiver has no changes.",
        "The sender has no changes and the receiver now uses a new implementation.",
    ),
    (
        "The importer still uses the old settings after the exporter configuration changed.",
        "The exporter still uses the old settings after the importer configuration changed.",
    ),
    (
        "Our latest deployment updated the source without touching the sink.",
        "Our latest deployment updated the sink without touching the source.",
    ),
    (
        "The receiver remains on the original revision and the sender has been upgraded.",
        "The receiver has been upgraded and the sender remains on the original revision.",
    ),
    (
        "The writer received a maintenance patch that did not affect the reader.",
        "The reader received a maintenance patch that did not affect the writer.",
    ),
    (
        "We did not modify the sink when we installed the new source.",
        "We did not modify the source when we installed the new sink.",
    ),
    (
        "This week the producer was revised and the consumer was left as shipped.",
        "This week the producer was left as shipped and the consumer was revised.",
    ),
    (
        "The subscriber stayed at its previous version throughout the publisher upgrade.",
        "Throughout the subscriber upgrade the publisher stayed at its previous version.",
    ),
)

CALIBRATION = (
    (
        "The service that sends each batch was patched while the service that receives it remained unchanged.",
        "The service that sends each batch remained unchanged while the service that receives it was patched.",
    ),
    (
        "With the decoder pinned to its previous build, we shipped a revised encoder.",
        "With the encoder pinned to its previous build, we shipped a revised decoder.",
    ),
    (
        "The upload client was rewritten and the receiving server kept its original code.",
        "The upload client kept its original code and the receiving server was rewritten.",
    ),
    (
        "The adapter that accepts the feed was left alone during replacement of the adapter that supplies it.",
        "The adapter that supplies the feed was left alone during replacement of the adapter that accepts it.",
    ),
    (
        "We changed how the emitter is configured without altering the listener.",
        "We changed how the listener is configured without altering the emitter.",
    ),
    (
        "The downstream endpoint has no changes in this release, which updates the upstream endpoint.",
        "The upstream endpoint has no changes in this release, which updates the downstream endpoint.",
    ),
    (
        "The job that creates the files was revised and the job that reads them was left untouched.",
        "The job that creates the files was left untouched and the job that reads them was revised.",
    ),
    (
        "The process accepting events remains as deployed, while the process emitting them has been replaced.",
        "The process accepting events has been replaced, while the process emitting them remains as deployed.",
    ),
)
