// The pipeline has process-wide state, as the Python original does (render.VOCAB, lexicon._cyrillic_greek), and
// several test classes set it: running test classes in parallel made results depend on scheduling.
[assembly: CollectionBehavior(DisableTestParallelization = true)]
