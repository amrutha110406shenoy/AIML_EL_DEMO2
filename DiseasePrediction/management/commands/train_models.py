from django.core.management.base import BaseCommand

from DiseasePrediction import ml


class Command(BaseCommand):
    help = 'Retrain and re-evaluate all models, then cache them in trained_models/engine.joblib.'

    def handle(self, *args, **options):
        self.stdout.write('Training 5 models and running 5-fold robustness evaluation...')
        engine = ml.build()
        ml.engine.cache_clear()
        for key, m in engine['metrics']['models'].items():
            self.stdout.write(f"  {key:<13} acc {m['accuracy']:.3f}  f1 {m['f1']:.3f}  "
                              f"top-1 @25% symptoms {m['robustness'][-1]['top1']:.3f}")
        self.stdout.write(self.style.SUCCESS(f'Saved {ml.ENGINE_PATH}'))
