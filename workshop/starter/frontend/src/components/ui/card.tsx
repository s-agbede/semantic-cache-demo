import type { HTMLAttributes } from 'react'
import { cn } from '../../lib/utils'

export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        'rounded-xl border border-border bg-[linear-gradient(180deg,rgba(255,255,255,0.88),rgba(255,255,255,0.74))] p-4 shadow-[0_14px_26px_rgba(17,24,39,0.06)] backdrop-blur-sm',
        className,
      )}
      {...props}
    />
  )
}
