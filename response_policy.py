"""Three retries per normal input; exhaustion ends the entire sample."""


class ResponsePolicy:
    def __init__(self, caps):
        if len(caps) != 4 or any(type(n) is not int or n <= 0 for n in caps):
            raise ValueError("Need initial request and exactly three retry budgets")
        self.caps = list(caps)
        self.retry_index = 0
        self.invalid_responses = 0
        self.total_retries = 0
        self.input_episode = 0

    @property
    def max_tokens(self):
        return self.caps[self.retry_index]

    def observe(self, *, finish_reason, parse_ok, no_action, points, refusal=False):
        # A truncated response is invalid even if its prefix contains coordinates.
        valid = finish_reason == "stop" and parse_ok and not refusal
        if valid and no_action and not points:
            self.retry_index = 0
            self.input_episode += 1
            return "continue_rejection"
        if valid and points and not no_action:
            return "parsed_answer"
        self.invalid_responses += 1
        if self.retry_index == 3:
            return "retry_exhausted"
        self.retry_index += 1
        self.total_retries += 1
        return "retry"
