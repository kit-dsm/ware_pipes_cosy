"""Objectives of a picker schedule, shared by pipelines and reference solutions."""

from ware_ops_algos.algorithms.algorithm_interfaces import ScheduledJob
from ware_ops_algos.domain_models import OrdersDomain


def schedule_objectives(scheduled_jobs: list[ScheduledJob], orders: OrdersDomain) -> dict:
    """Total picking time, makespan and total tardiness of a schedule.

    A scheduled job spans its tour setup and processing, so total picking time
    sums job durations. An order is complete when its batch's job ends; orders
    without a due date add no tardiness. ``comprehensive`` is the unweighted
    sum used by Ma et al. (EJOR 2026).
    """
    due_dates = {order.order_id: order.due_date for order in orders.orders}
    total_picking_time = sum(job.end_time - job.start_time for job in scheduled_jobs)
    makespan = max((job.end_time for job in scheduled_jobs), default=0.0)
    total_tardiness = sum(
        max(0.0, job.end_time - due_dates[order_id])
        for job in scheduled_jobs for order_id in job.order_numbers
        if due_dates.get(order_id) is not None
    )
    return {
        "total_picking_time": float(total_picking_time),
        "makespan": float(makespan),
        "total_tardiness": float(total_tardiness),
        "comprehensive": float(total_picking_time + makespan + total_tardiness),
        "n_batches": len(scheduled_jobs),
    }
