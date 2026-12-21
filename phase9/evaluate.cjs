const I=require('../demo/integrity.js');
const detector=I.trainDetector(I.TRAIN_SEEDS);
console.log(JSON.stringify({scope:'Controlled synthetic checkpoint benchmark; model score is not evidence of authorization. 0.5 classifier decision is used for evaluation only.',trainSeeds:I.TRAIN_SEEDS,testSeeds:I.TEST_SEEDS,...I.benchmark(detector)},null,2));
