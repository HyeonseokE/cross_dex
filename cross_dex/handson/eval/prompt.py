"""Which sentence the evaluator gives to the policy. Default: the authors' draw, unchanged."""
import os


def install_prompt():
    """CROSSHAND_PROMPT=canonical: every episode gets the task's canonical sentence, the one the policies were trained on.  Unset or `authors`: the authors' draw (20 % canonical, 80 % one of 32
    paraphrases).  Each of our five tasks has a single goal, so the sentence carries no other information.  PROMPT.json records what was given."""
    how = os.environ.get('CROSSHAND_PROMPT', 'authors'); assert how in ('canonical', 'authors'), how
    if how == 'authors':
        return
    from handson.tasks import language as T
    sample = T.sample

    def canonical(task, values, seed):
        assert len(T.bank()['tasks'][task]['goals']) == 1, f'{task}: more than one goal'; r = sample(task, values, seed)
        return dict(r, prompt=r['canonical_prompt'], prompt_variant='canonical', prompt_variant_index=None, authors_draw=r['prompt_variant'])
    T.sample = canonical; print('PROMPT canonical', flush=True)
