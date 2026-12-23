import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import video_eval as ve


class FastTests(unittest.TestCase):
    def test_dedup_and_oom(self):
        ids = dict(uniform=[0],gift=[1],numpy=[1],time=[2])
        calls = []
        def predict(keys):
            calls.append(len(keys))
            if len(keys)>1:
                raise MemoryError
            return [keys[0][0]]
        clear = MagicMock()
        with patch("builtins.print"):
            mapped, size, n = ve.answer_unique(ids,4,predict,MemoryError,clear)
        self.assertEqual(list(mapped.values()),[0,1,1,2])
        self.assertEqual((calls,size,n),([3,1,1,1],1,3))
        clear.assert_called_once()
        with self.assertRaises(MemoryError):
            ve.answer_unique(ids,1,MagicMock(side_effect=MemoryError),MemoryError,clear)

    def test_long_query(self):
        for length in (64,65,129,188,257):
            chunks = ve.text_chunks(np.arange(length)[None,:],64)
            self.assertEqual(np.unique(np.concatenate(chunks)).size,length)
            self.assertLessEqual(chunks[0].shape[1],64)

    def test_joint_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(videoID=str(i//3),question_id=str(i),duration="short",
                         answer="A",question=str(i),options=["A","B","C","D"]) for i in range(6)]
            modules = {m:MagicMock() for m in ("torch","siglip","irreplaceability","transformers")}
            torch=modules["torch"]
            torch.cuda.OutOfMemoryError = MemoryError
            torch.__version__="mock"
            torch.cuda.get_device_name.return_value="mock"
            torch.cuda.max_memory_allocated.return_value=1
            modules["irreplaceability"].select_keyframes.side_effect=lambda x,t,k:np.arange(k)
            def generate(proc,model,frames,keys,prompt):
                return [("A","A")]*len(keys)
            with patch.dict("sys.modules",modules), patch.dict("os.environ",GIFT_ROOT=tmp), \
                 patch("sys.argv",["test","--fast","--batch-size","4","--k","8","16"]), patch("builtins.print"), \
                 patch("shutil.disk_usage",return_value=MagicMock(free=100*1024**3)), \
                 patch.object(ve,"samples",return_value=[(Path("a"),rows[:3]),(Path("b"),rows[3:])]), \
                 patch.object(ve,"model_source",return_value="mock") as source, \
                 patch.object(ve,"decode",return_value=list(range(128))) as decode, \
                 patch.object(ve,"encode_video") as images,patch.object(ve,"encode_query") as queries, \
                 patch.object(ve,"select",side_effect=lambda f,t,k,**kw:np.arange(k)), \
                 patch.object(ve,"generate_batch",side_effect=generate) as batches:
                ve.main()
                self.assertEqual([source.call_count,decode.call_count,images.call_count,
                                  queries.call_count,batches.call_count],[2,2,2,6,12])
                for k in (8,16):
                    out=Path(tmp)/"pilot"/"fast-v1-b4"/str(k)
                    self.assertEqual(json.loads((out/"summary.json").read_text())["short"]["n"],6)
                    self.assertEqual(json.loads((out/"0.json").read_text())["generation_calls"],1)

    def test_serial_independent(self):
        ids = dict.fromkeys(ve.METHODS, [1,2])
        predict = MagicMock(return_value=[("A","A")])
        ve.serial_answers(ids,predict)
        self.assertEqual(predict.call_count, 4)
        predict.side_effect = [[("A","A")],[("B","B")]]
        with self.assertRaises(RuntimeError):
            ve.serial_answers(ids,predict)

    def test_reference_features(self):
        torch = MagicMock()
        torch.cat.side_effect = np.concatenate
        scorer = MagicMock(side_effect=lambda frames,q:(np.array(frames),q,None))
        with patch.dict("sys.modules", {"torch":torch}):
            for q in ["a","b"]:
                x,t = ve.reference_features(scorer,list(range(128)),q)
                np.testing.assert_array_equal(x,np.arange(128))
                self.assertEqual(t,q)
        self.assertEqual(scorer.call_count,16)
