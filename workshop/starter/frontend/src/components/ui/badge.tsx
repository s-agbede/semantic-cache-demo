import type { HTMLAttributes } from 'react'
import { cn } from '../../lib/utils'

type BadgeProps = HTMLAttributes<HTMLSpanElement> & {
  variant?: 'default' | 'success' | 'warning'
}

export function Badge({ className, variant = 'default', ...props }: BadgeProps) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium',
        variant === 'default' && 'border-border bg-panel text-muted',
        variant === 'success' && 'border-[#93c5fd] bg-[#e8f0ff] text-[#1e40af]',
        variant === 'warning' && 'border-[#fcd34d] bg-[#fffbeb] text-[#92400e]',
        className,
      )}
      {...props}
    />
  )
}
