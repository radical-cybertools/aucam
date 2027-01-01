"""The controller: which structures still need a label, and when to stop. It never sees a recipe.

From AuCaM: CampaignController, LaunchRequest, decide, on_complete, get_summary, goal_type, goal_n.
"""

from aucam import CampaignController, LaunchRequest


class LabelController(CampaignController):
    def __init__(self, todo, wanted, max_tries):
        # The goal: end the campaign after `wanted` successful "label" runs.
        super().__init__(goal_type="label", goal_n=wanted)
        self.todo = todo                  # structure name -> what its run needs to know
        self.max_tries = max_tries
        self.waiting = list(todo)         # structures to ask for at the next decision
        self.tries = {}                   # structure name -> how many runs it has had
        self.gave_up = []

    def decide(self, obs):
        """AuCaM calls this every cycle. We hand back the runs we want."""
        result = super().decide(obs)      # keeps AuCaM's own goal check
        for name in self.waiting:
            self.tries[name] = self.tries.get(name, 0) + 1
            result.launch_requests.append(LaunchRequest.make("label", context=self.todo[name]))
        self.waiting = []
        return result

    def on_complete(self, result):
        """AuCaM calls this each time a run ends. returncode 0 = fine, above 0 = failed."""
        super().on_complete(result)
        name = result.final_metrics.get("structure")
        if result.returncode > 0 and name:
            if self.tries[name] < self.max_tries:
                self.waiting.append(name)     # ask again at the next decision
            else:
                self.gave_up.append(name)

    def get_summary(self):
        return {"tries": self.tries, "gave_up": self.gave_up}
