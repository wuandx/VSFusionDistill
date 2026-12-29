"""CPU synthetic teacher and M4 round trips, never writes to real job directories."""
from tempfile import TemporaryDirectory
from marine_debris_c2kd.demo import generate
from .run import OUT, JOBS, Path, Config, load_detector, fit, model_sha, logging, MMLogger, torch

def check():
    torch.set_num_threads(2)
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    assert [j[0] for j in JOBS[4:10]]==['M4-s11','teacher-M','M4-M-s11','teacher-L','M4-L-s11','A0-s23']
    initial=OUT/'init/sonar11.pt'
    base,_=load_detector(initial)
    classes=base.classes
    base_hash=model_sha(base)
    del base
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        train=generate(d,'train',8,101)
        val=generate(d,'val',4,102)
        for manifest in (train,val):
            content=manifest.read_text()
            for old,new in zip(('bottle','can','bag','net'),classes):
                content=content.replace('"'+old+'"','"'+new+'"')
            manifest.write_text(content)
        for scale in 'ml':
            path=OUT/'init'/f'optical0-{scale}.pt'
            folder=d/scale
            def config(arm,seed):
                return Config(arm,classes,size=96,epochs=2,batch=4,seed=seed,lr=.00001,
                              synthetic=True,input_format='bgr255')
            t=fit(config('A0',0),train,val,folder,initial=path,role='optical')
            assert load_detector(folder/'optical.pt')[0].scale==scale
            kwargs=dict(initial=initial,optical=folder/'optical.pt')
            args=(config('M4',11),train,val,d/('student-'+scale))
            fit(*args,**kwargs,pause_after=1)
            m=fit(*args,**kwargs,resume=True)
            assert m['initial']==base_hash and m['teacher_start']==t['state_sha256']
            assert m['teacher_end']!=m['teacher_start'] and m['predictions_equal_after_reload']
            assert load_detector(args[-1]/'sonar.pt')[0].scale=='s'
            print(scale,'passed')
if __name__=='__main__':
    check()
