from django import template

register = template.Library()


@register.filter
def pct(value, digits=0):
    """0.8732 -> '87%' ; with digits=1 -> '87.3%'."""
    return f'{float(value) * 100:.{int(digits)}f}%'
