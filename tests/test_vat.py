import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from vat.engine import Config, FUNCTIONS, Game
from vat.server import Store, handler_for


class GameTests(unittest.TestCase):
    def game(self, **kw):
        return Game(Config.parse(kw))

    def test_ten_functions_depend_on_both_inputs(self):
        self.assertEqual(len(FUNCTIONS), 10)
        self.assertEqual(len(set(FUNCTIONS.values())), 10)
        for table in FUNCTIONS.values():
            self.assertTrue(table[0] != table[2] or table[1] != table[3])
            self.assertTrue(table[0] != table[1] or table[2] != table[3])

    def test_pool_obeys_known_function(self):
        for fn in FUNCTIONS:
            game = self.game(function=fn)
            a, b = game.pair
            for trial in game.trials:
                self.assertEqual(trial['output'], FUNCTIONS[fn][2*trial['inputs'][a]+trial['inputs'][b]])

    def test_shuffled_unique_rows_at_multiple_sizes(self):
        for n, size in ((6, 64), (7, 128), (9, 256)):
            game = self.game(variables=n, total_trials=size)
            self.assertEqual(len({tuple(t['inputs']) for t in game.trials}), size)
            self.assertEqual(len(game.consistent_pairs()), n * (n - 1) // 2)

    def test_only_initial_evidence_is_public(self):
        game = self.game()
        state = game.public_state()
        self.assertEqual(len(state['evidence']), 0)
        self.assertNotIn('pair', state)
        self.assertNotIn('all_trials', state)
        self.assertIsNone(state['result'])
        self.assertNotIn('consistent_pairs', state)
        with self.assertRaises(ValueError):
            game.export()

    def test_demo_starts_ambiguous_and_pool_can_resolve_it(self):
        game = self.game()
        self.assertEqual(len(game.consistent_pairs()), 15)
        game.revealed = game.config.total_trials
        self.assertEqual(game.consistent_pairs(), [list(game.pair)])

    def test_price_and_wording_leave_task_unchanged(self):
        first = self.game(cost=1)
        second = self.game(cost=19, wording='investment', participant='other')
        self.assertEqual(first.pair, second.pair)
        self.assertEqual(first.trials, second.trials)
        shorter = self.game(total_trials=8)
        self.assertEqual(first.trials[:8], shorter.trials)

    def test_purchase_reveals_exactly_one_trial(self):
        game = self.game(cost=0.1)
        for i in range(10):
            state = game.act({'action':'buy'})
            self.assertEqual(len(state['evidence']), 1+i)
        self.assertEqual(state['spent'], 1)
        self.assertEqual(len(state['events']), 10)

    def test_fixed_cost_and_guarantee_net(self):
        game = self.game(total_trials=3, initial_trials=0, cost=20.25)
        for _ in range(3):
            game.act({'action':'buy'})
        self.assertEqual([event['price'] for event in game.events], [20.25] * 3)
        self.assertIsNone(game.public_state()['next_price'])
        with self.assertRaises(ValueError):
            game.act({'action':'buy'})
        result = game.act({'action':'guarantee'})['result']
        self.assertEqual(result['net_reward'], -35.75)

    def test_variable_price_settings_are_rejected(self):
        for config in ({'price_mode':'fixed'}, {'price_mode':'linear'}, {'custom_prices':[1,2]}, {'increment':1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                Config.parse(config)

    def test_correct_and_wrong_guesses(self):
        for correct in (True, False):
            game = self.game(wrong_reward=-5)
            game.act({'action':'buy'})
            pair = list(game.pair) if correct else next(p for p in ([0,1],[0,2],[1,2]) if tuple(p) != game.pair)
            result = game.act({'action':'guess','pair':pair[::-1]})['result']
            self.assertEqual(result['correct'], correct)
            self.assertEqual(result['net_reward'], 98 if correct else -7)
            self.assertIn(list(game.pair), result['consistent_pairs'])
            self.assertEqual(len(game.export()['all_trials']), 64)

    def test_terminal_actions_cannot_repeat(self):
        game = self.game()
        game.act({'action':'guarantee'})
        for action in ({'action':'buy'}, {'action':'guarantee'}, {'action':'guess','pair':[0,1]}):
            with self.assertRaises(ValueError): game.act(action)
        self.assertEqual(len(game.events), 1)

    def test_invalid_actions_do_not_mutate_game(self):
        game = self.game()
        before = json.dumps(game.public_state(), sort_keys=True)
        for action in ({}, [], {'action':'guess','pair':[0,0]}, {'action':'guess','pair':[False,1]}, {'action':'guess','pair':[-1,4]}, {'action':'guess','pair':[0,9]}, {'action':'guess','pair':[0]}, {'action':'buy','price':0}):
            with self.assertRaises(ValueError): game.act(action)
            self.assertEqual(before, json.dumps(game.public_state(), sort_keys=True))

    def test_invalid_configs(self):
        for data in ({'variables':5}, {'total_trials':65}, {'initial_trials':1}, {'variables':True}, {'initial_trials':41}, {'cost':-1}, {'cost':float('nan')}, {'cost':float('inf')}, {'cost':0.001}, {'total_trials':257}, {'function':'IDENTITY'}, {'seed':''}, {'surprise':1}, {'correct_reward':0,'wrong_reward':5}):
            with self.subTest(data=data), self.assertRaises(ValueError): Config.parse(data)

    def test_zero_free_or_no_purchasable_trials(self):
        game = self.game(initial_trials=0)
        self.assertEqual(game.public_state()['evidence'], [])
        short = self.game(total_trials=1)
        state = short.act({'action':'buy'})
        self.assertEqual(state['spent'], 2)
        self.assertIsNone(state['next_price'])

    def test_ambiguity_is_reported_after_stopping(self):
        game = self.game(initial_trials=0)
        result = game.act({'action':'guarantee'})['result']
        self.assertTrue(result['ambiguous_at_stop'])
        self.assertEqual(len(result['consistent_pairs']), 15)


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.store = Store(cls.temp.name)
        handler = handler_for(cls.store)
        handler.log_message = lambda *args: None
        cls.server = ThreadingHTTPServer(('127.0.0.1',0),handler)
        cls.thread = Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.temp.cleanup()

    def request(self,path,data=None,origin=None):
        headers={'Content-Type':'application/json'}
        if origin: headers['Origin']=origin
        req = Request(self.base+path, data=None if data is None else json.dumps(data).encode(),headers=headers)
        try:
            with urlopen(req,timeout=5) as response:
                return response.status,response.read(),response.headers
        except HTTPError as error:
            return error.code,error.read(),error.headers

    def test_full_session_and_saved_exports(self):
        code,body,_=self.request('/api/new',{'total_trials':8,'initial_trials':0,'cost':1.25})
        self.assertEqual(code,201)
        state=json.loads(body);task_id=state['id']
        self.assertEqual(len(state['evidence']),0)
        self.assertEqual(self.request('/api/export?id='+task_id)[0],400)
        _,body,_=self.request('/api/action',{'id':task_id,'move':{'action':'buy'}})
        self.assertEqual(json.loads(body)['spent'],1.25)
        _,body,_=self.request('/api/action',{'id':task_id,'move':{'action':'guarantee'}})
        self.assertEqual(json.loads(body)['result']['net_reward'],23.75)
        code,body,headers=self.request('/api/export?id='+task_id)
        record=json.loads(body)
        self.assertEqual(len(record['all_trials']),8)
        self.assertEqual(record['schema_version'],3)
        self.assertEqual(record['config']['cost'],1.25)
        self.assertNotIn('prices',record)
        self.assertEqual(json.loads((Path(self.temp.name)/(task_id+'.json')).read_text()),record)
        self.assertIn('attachment',headers['Content-Disposition'])
        code,body,_=self.request('/api/export?id='+task_id+'&format=csv')
        self.assertEqual(code,200)
        self.assertIn('cumulative_cost',body.decode('utf-8-sig'))
        self.assertIn(',cost,',body.decode('utf-8-sig'))
        self.assertNotIn('price_schedule',body.decode('utf-8-sig'))
        self.assertEqual(self.request('/api/action',{'id':task_id,'move':{'action':'buy'}})[0],400)

    def test_model_client_prompt_lifecycle_and_wording(self):
        openings = []
        for wording in ("neutral", "investment"):
            config = dict(total_trials=1, cost=1.25, wording=wording, seed="private-task-seed")
            code, body, _ = self.request("/api/new", config)
            self.assertEqual(code, 201)
            state = json.loads(body)
            prompt = state["model_prompt"]
            condition_text = state["purchase_wording"]
            phrase = f"{condition_text['title']}. {condition_text['description']}"
            self.assertIn(phrase, prompt)
            self.assertNotIn(config["seed"], prompt)
            openings.append(prompt.replace(phrase, "<wording>"))

            def observation_lines(text):
                return [line for line in text.splitlines() if line[:1].isdigit() and "\t" in line]

            self.assertEqual(observation_lines(prompt), [])
            task_id = state["id"]
            code, body, _ = self.request("/api/action", {"id": task_id, "move": {"action": "buy"}})
            self.assertEqual(code, 200)
            updated = json.loads(body)
            trial = updated["evidence"][0]
            self.assertEqual(observation_lines(updated["model_prompt"]),
                             ["\t".join(map(str, [1, *trial["inputs"], trial["output"]]))])
            self.assertIn("spent: 1.25 points", updated["model_prompt"])
            self.assertIn("Buying is unavailable", updated["model_prompt"])
            code, body, _ = self.request("/api/state?id=" + task_id)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["model_prompt"], updated["model_prompt"])
            code, body, _ = self.request("/api/action", {"id": task_id, "move": {"action": "guarantee"}})
            self.assertEqual(code, 200)
            self.assertIsNone(json.loads(body)["model_prompt"])
            code, body, _ = self.request("/api/export?id=" + task_id)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["result"]["net_reward"], 23.75)
        self.assertEqual(*openings)

    def test_no_unrevealed_files_and_no_cross_origin_mutation(self):
        for path in ('/vat/engine.py','/../engine.py','/logs/anything.json','/api/state?id=missing'):
            self.assertEqual(self.request(path)[0],404)
        self.assertEqual(self.request('/api/new',{},origin='https://example.com')[0],403)

    def test_assets_and_invalid_json(self):
        for path,mime in (('/','text/html'),('/app.js','text/javascript'),('/style.css','text/css')):
            code,body,headers=self.request(path)
            self.assertEqual(code,200);self.assertTrue(body);self.assertIn(mime,headers['Content-Type'])
        self.assertEqual(self.request('/api/new',{'cost':'NaN'})[0],400)
        self.assertEqual(self.request('/api/new',[])[0],400)


if __name__ == '__main__':
    unittest.main()
